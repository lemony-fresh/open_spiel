# Copyright 2026 The Thud-on-OpenSpiel authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inference speed of our network's shape: batch norms folded, memory layout.

thud/PLAN.md, the speed levers (2026-11-11): would folding each batch norm into the
convolution before it, or the channels-last memory layout (NHWC), make inference faster?
A stand-in with the structure of thud/az/model.cc's resnet_conv_policy (the input block,
residual blocks, the value head and the convolutional policy head, the legal moves' entries
read from the policy planes as VPNetModel's legal policy does), random weights and batch-norm
statistics, in evaluation mode — the same LibTorch kernels as our C++ programs (the pip
wheel's library, CLAUDE.md), so the ratios carry over; the absolute times are not the C++
programs' (Python's overhead per operation is larger).

Four variants: plain, folded, channels-last, both. Before timing, each variant's outputs
are compared with the plain network's in float32 (the test that the fold and the layout
compute the same function; the control: a fold that ignores the batch norm's epsilon must
differ by more than the tolerance). Then `procs` processes infer at once, each with
`threads` LibTorch threads (the trainer: 3 inference threads at OMP_NUM_THREADS=2; matches:
several evaluators at 1), each variant for `seconds`, the variants interleaved over
`rounds` rounds so that drift (the laptop's heat throttle) hits them alike. Prints one
JSON line per (round, variant) and a summary per variant: batches a second in all, the
median over rounds, and the ratio to plain.

  python3 thud/experiments/layout_bench.py [--width 64 --depth 4 --batch 16 \
    --procs 3 --threads 2 --dtype bfloat16 --device cpu --seconds 10 --rounds 3]

On a GPU (--device cuda), procs share it; float16 is also offered there.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time

import torch
from torch import nn

BOARD = 15
INPUT_PLANES = 6 + 50  # The observation and the feature planes (thud_features.h).
POLICY_PLANES = 120  # thud.h: kNumPolicyPlanes.
EPS = 0.001  # model.cc: the batch norms' epsilon.
VARIANTS = ("plain", "folded", "channels_last", "folded_channels_last")


def bn(channels):
  return nn.BatchNorm2d(channels, eps=EPS, momentum=0.01)


class Block(nn.Module):

  def __init__(self, width):
    super().__init__()
    self.conv1, self.bn1 = nn.Conv2d(width, width, 3, padding=1), bn(width)
    self.conv2, self.bn2 = nn.Conv2d(width, width, 3, padding=1), bn(width)

  def forward(self, x):
    y = torch.relu(self.bn1(self.conv1(x)))
    return torch.relu(self.bn2(self.conv2(y)) + x)


class Net(nn.Module):
  """model.cc's resnet_conv_policy, as VPNetModel infers with the legal policy."""

  def __init__(self, width, depth):
    super().__init__()
    self.input_conv, self.input_bn = nn.Conv2d(INPUT_PLANES, width, 3, padding=1), bn(width)
    self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
    self.value_conv, self.value_bn = nn.Conv2d(width, 1, 1), bn(1)
    self.value_linear1 = nn.Linear(BOARD * BOARD, width)
    self.value_linear2 = nn.Linear(width, 1)
    self.policy_conv1, self.policy_bn = nn.Conv2d(width, width, 3, padding=1), bn(width)
    self.policy_conv2 = nn.Conv2d(width, POLICY_PLANES, 3, padding=1)

  def forward(self, x, rows, entries):
    x = torch.relu(self.input_bn(self.input_conv(x)))
    for block in self.blocks:
      x = block(x)
    v = torch.relu(self.value_bn(self.value_conv(x))).flatten(1)
    v = torch.tanh(self.value_linear2(torch.relu(self.value_linear1(v))))
    planes = self.policy_conv2(torch.relu(self.policy_bn(self.policy_conv1(x)))).flatten(1)
    return v, planes[rows, entries]


def randomise(net, generator):
  """Random weights and batch-norm statistics, as a trained network's would be: not 0/1."""
  with torch.no_grad():
    for m in net.modules():
      if isinstance(m, nn.BatchNorm2d):
        m.weight.uniform_(0.5, 1.5, generator=generator)
        m.bias.normal_(0, 0.2, generator=generator)
        m.running_mean.normal_(0, 0.5, generator=generator)
        m.running_var.uniform_(0.2, 3, generator=generator)


def fold(net, use_eps=True):
  """Each batch norm folded into the convolution before it, then replaced by the identity."""
  pairs = [("input_conv", "input_bn"), ("value_conv", "value_bn"),
           ("policy_conv1", "policy_bn")]
  modules = [(net, a, b) for a, b in pairs]
  for block in net.blocks:
    modules += [(block, "conv1", "bn1"), (block, "conv2", "bn2")]
  with torch.no_grad():
    for owner, conv_name, bn_name in modules:
      conv, norm = getattr(owner, conv_name), getattr(owner, bn_name)
      scale = norm.weight / torch.sqrt(norm.running_var + (norm.eps if use_eps else 0))
      conv.weight.mul_(scale.view(-1, 1, 1, 1))
      conv.bias.copy_((conv.bias - norm.running_mean) * scale + norm.bias)
      setattr(owner, bn_name, nn.Identity())
  return net


def make(variant, width, depth, dtype, device, seed=1, use_eps=True):
  generator = torch.Generator().manual_seed(seed)
  torch.manual_seed(seed)
  net = Net(width, depth)
  randomise(net, generator)
  net.eval()
  if variant.startswith("folded"):
    fold(net, use_eps)
  net = net.to(device=device, dtype=dtype)
  if variant.endswith("channels_last"):
    net = net.to(memory_format=torch.channels_last)
  return net


def inputs(batch, device, seed=2, legal=150):
  """A batch of 0/1 planes and `legal` entries a position (the dwarfs ~250, the trolls ~30)."""
  generator = torch.Generator().manual_seed(seed)
  x = (torch.rand(batch, INPUT_PLANES, BOARD, BOARD, generator=generator) < 0.1).float()
  rows = torch.arange(batch).repeat_interleave(legal)
  entries = torch.randint(0, POLICY_PLANES * BOARD * BOARD, (batch * legal,),
                          generator=generator)
  return x.to(device), rows.to(device), entries.to(device)


def infer(net, variant, x, rows, entries, dtype):
  x = x.to(dtype)  # As VPNetModel: the float observation cast to the trunk's type.
  if variant.endswith("channels_last"):
    x = x.contiguous(memory_format=torch.channels_last)
  v, p = net(x, rows, entries)
  return v.float(), p.float()


def test_variants(args):
  """Every variant computes the plain network's function (float32); the fold's control."""
  x, rows, entries = inputs(args.batch, "cpu")
  results = {}
  with torch.inference_mode():
    ref = infer(make("plain", args.width, args.depth, torch.float32, "cpu"), "plain", x, rows,
                entries, torch.float32)
    for variant in VARIANTS[1:]:
      out = infer(make(variant, args.width, args.depth, torch.float32, "cpu"), variant, x,
                  rows, entries, torch.float32)
      results[variant] = max((a - b).abs().max().item() for a, b in zip(out, ref))
    wrong = infer(make("folded", args.width, args.depth, torch.float32, "cpu", use_eps=False),
                  "folded", x, rows, entries, torch.float32)
    results["control_fold_without_eps"] = max(
        (a - b).abs().max().item() for a, b in zip(wrong, ref))
  scale = max(r.abs().max().item() for r in ref)
  ok = all(results[v] <= args.tolerance * max(1.0, scale) for v in VARIANTS[1:])
  ok &= results["control_fold_without_eps"] > args.tolerance * max(1.0, scale)
  print(json.dumps({"test": True, "pass": ok, "max_abs_diff": results,
                    "output_scale": scale, "tolerance": args.tolerance}), flush=True)
  return ok


def worker(args, index, barrier, results):
  torch.set_num_threads(args.threads)
  dtype = getattr(torch, args.dtype)
  nets = {v: make(v, args.width, args.depth, dtype, args.device) for v in VARIANTS}
  x, rows, entries = inputs(args.batch, args.device, seed=2 + index)
  sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)
  with torch.inference_mode():
    for v in VARIANTS:  # Warm-up: kernels chosen, memory allocated.
      for _ in range(20):
        infer(nets[v], v, x, rows, entries, dtype)
    sync()
    for _ in range(args.rounds):
      for v in VARIANTS:
        barrier.wait()
        count, start = 0, time.perf_counter()
        while time.perf_counter() - start < args.seconds:
          infer(nets[v], v, x, rows, entries, dtype)
          count += 1
        sync()
        results.put((v, count, time.perf_counter() - start))


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--width", type=int, default=64)
  parser.add_argument("--depth", type=int, default=4)
  parser.add_argument("--batch", type=int, default=16)
  parser.add_argument("--procs", type=int, default=3)
  parser.add_argument("--threads", type=int, default=2)
  parser.add_argument("--dtype", default="bfloat16",
                      choices=("float32", "bfloat16", "float16"))
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seconds", type=float, default=10)
  parser.add_argument("--rounds", type=int, default=3)
  parser.add_argument("--tolerance", type=float, default=1e-4)
  parser.add_argument("--test_only", action="store_true")
  args = parser.parse_args()
  if not test_variants(args):
    sys.exit("FAIL: a variant does not compute the plain network's function")
  if args.test_only:
    return
  ctx = mp.get_context("spawn")
  barrier, results = ctx.Barrier(args.procs + 1), ctx.Queue()
  procs = [ctx.Process(target=worker, args=(args, i, barrier, results))
           for i in range(args.procs)]
  for p in procs:
    p.start()
  rates = {v: [] for v in VARIANTS}
  for r in range(args.rounds):
    for v in VARIANTS:
      barrier.wait()  # All workers start this variant together.
      got = [results.get() for _ in procs]
      assert all(g[0] == v for g in got)
      rate = sum(count / seconds for _, count, seconds in got)
      rates[v].append(rate)
      print(json.dumps({"round": r, "variant": v, "batches_per_s": round(rate, 1),
                        "positions_per_s": round(rate * args.batch)}), flush=True)
  for p in procs:
    p.join()
  median = {v: sorted(x)[len(x) // 2] for v, x in rates.items()}
  for v in VARIANTS:
    print(json.dumps({"summary": True, "variant": v, "width": args.width, "depth": args.depth,
                      "batch": args.batch, "procs": args.procs, "threads": args.threads,
                      "dtype": args.dtype, "device": args.device,
                      "median_batches_per_s": round(median[v], 1),
                      "ratio_to_plain": round(median[v] / median["plain"], 3),
                      "rounds": [round(x, 1) for x in rates[v]]}), flush=True)


if __name__ == "__main__":
  main()
