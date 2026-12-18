"""Final ERank experiments. Use the notebooks or the budgeted 'launch' command."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

# Hard limits include preflight, downloading, fitting and evaluation. The first
# launch starts a shared wall-clock window, including time between notebooks.
SUITE_SECONDS = 14 * 3600 + 45 * 60
MODEL_SECONDS = {"resnet18": 6 * 3600 + 30 * 60, "vit": 8 * 3600}


def atomic_file(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def write_json(path, value):
    atomic_file(path, lambda p: p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    ))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def write(tmp):
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(val) if isinstance(val, (list, tuple)) else val
                                 for key, val in row.items()})

    atomic_file(path, write)


def run_monitored(command, timeout, log_path):
    deadline = time.monotonic() + timeout
    with log_path.open("ab") as log, log_path.open("rb") as reader:
        reader.seek(0, os.SEEK_END)
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                while True:
                    print(reader.read().decode("utf-8", errors="replace"), end="", flush=True)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    try:
                        status = process.wait(timeout=min(3., remaining))
                    except subprocess.TimeoutExpired:
                        continue
                    print(reader.read().decode("utf-8", errors="replace"), end="", flush=True)
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                    return
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def launch(arch, root, data_root, smoke=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".active"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Уже есть запуск в {root}. После аварийного закрытия проверьте, "
                           "что worker остановлен, прежде чем убрать .active.") from exc
    try:
        budget_file = root / "budget.json"
        # A smoke run has a separate results directory and time ledger.
        mode = "synthetic_smoke" if smoke else "full"
        now = time.time()
        budget = read_json(budget_file) if budget_file.exists() else {
            "mode": mode, "started_at": now,
            "deadline": now + (600 if smoke else SUITE_SECONDS), "models": {}}
        if budget["mode"] != mode:
            raise ValueError("Для smoke и полного прогона используйте разные каталоги.")
        slot = budget["models"].setdefault(arch, {
            "started_at": now,
            "deadline": min(budget["deadline"], now + (300 if smoke else MODEL_SECONDS[arch]))})
        write_json(budget_file, budget)
        model_dir = root / arch
        model_dir.mkdir(exist_ok=True)
        plan_file = model_dir / "plan.json"
        if plan_file.exists() and read_json(plan_file)["protocol"]["sha256"] != source_hash():
            raise RuntimeError(f"План в {model_dir} относится к другой версии. Укажите новый RUN_ROOT.")
        status_file = model_dir / "status.json"
        if status_file.exists() and read_json(status_file)["status"] == "complete":
            print(f"{arch}: complete in {model_dir}", flush=True)
            return
        timeout = min(slot["deadline"], budget["deadline"]) - time.time()
        if timeout <= 0:
            write_json(status_file, {"status": "time_limit", "arch": arch})
            raise RuntimeError(f"Время серии исчерпано. Доступные результаты: {model_dir}")
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", arch,
                   "--output", str(root), "--data", str(Path(data_root).resolve())]
        if smoke:
            command.append("--smoke")
        try:
            run_monitored(command, timeout, model_dir / "train.log")
        except subprocess.TimeoutExpired as exc:
            write_json(status_file, {"status": "time_limit", "arch": arch})
            raise RuntimeError(f"Worker остановлен по таймеру. Промежуточные данные: {model_dir}") from exc
        except subprocess.CalledProcessError:
            status = "preflight_rejected" if (model_dir / "preflight_rejected.json").exists() else "failed"
            write_json(status_file, {"status": status, "arch": arch, "log": "train.log"})
            raise
        except KeyboardInterrupt:
            write_json(status_file, {"status": "interrupted", "arch": arch, "log": "train.log"})
            raise
    finally:
        lock.rmdir()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "worker"))
    parser.add_argument("arch", choices=MODEL_SECONDS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "launch":
        launch(args.arch, args.output, args.data, args.smoke)
    else:
        worker(args.arch, args.output, args.data, args.smoke)


# torch imports are below the lightweight launcher code so they are covered
# by the worker's timeout even when the CLI is invoked on a new machine.
if __name__ == "__main__" and sys.argv[1:2] == ["launch"]:
    cli()
    sys.exit()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, hidden, cout, stride, rank=None):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, hidden, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.conv2 = (nn.Conv2d(hidden, cout, 3, padding=1, bias=False) if rank is None else
                      nn.Sequential(nn.Conv2d(hidden, rank, 3, padding=1, bias=False),
                                    nn.Conv2d(rank, cout, 1, bias=False)))
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Identity()
        if cin != cout or stride != 1:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                          nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, widths, classes, stages, ranks=None):
        super().__init__()
        cin = stages[0]
        self.stem = nn.Sequential(nn.Conv2d(3, cin, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(cin), nn.ReLU())
        self.blocks = nn.ModuleList()
        ranks = [None] * len(widths) if ranks is None else ranks
        for i, (hidden, rank) in enumerate(zip(widths, ranks, strict=True)):
            cout = stages[i // 2]
            self.blocks.append(ResBlock(cin, hidden, cout, 2 if i and i % 2 == 0 else 1, rank))
            cin = cout
        self.head = nn.Linear(cin, classes)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean((2, 3)))


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, width, rank=None):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, width)
        self.fc2 = (nn.Linear(width, dim) if rank is None else
                    nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, dim)))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(
            b, t, 3, self.heads, d // self.heads
        ).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(attended)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViT(nn.Module):
    def __init__(self, widths, classes, dim, heads, patch, ranks):
        super().__init__()
        self.tokens = (32 // patch) ** 2
        self.dim = dim
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, self.tokens, dim))
        if ranks is None:
            ranks = [None] * len(widths)
        self.blocks = nn.ModuleList(ViTBlock(dim, heads, width, rank)
                                    for width, rank in zip(widths, ranks))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)
        nn.init.trunc_normal_(self.pos, std=.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(1))


def incoming(model):
    return [block.conv1 if isinstance(block, ResBlock) else block.fc1 for block in model.blocks]


def outgoing(model):
    return [block.conv2 if isinstance(block, ResBlock) else block.fc2 for block in model.blocks]


@torch.no_grad()
def measure_size(model):
    """Count one-image conv/linear MACs plus both attention products."""
    total = 0

    def count(layer, args, out):
        nonlocal total
        if isinstance(layer, nn.Conv2d):
            total += out.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
        else:
            total += out.numel() * layer.in_features

    handles = [layer.register_forward_hook(count) for layer in model.modules()
               if isinstance(layer, (nn.Conv2d, nn.Linear))]
    try:
        model.eval()
        model(torch.zeros(1, 3, 32, 32, device=next(model.parameters()).device))
    finally:
        for handle in handles:
            handle.remove()
    if isinstance(model, ViT):
        total += len(model.blocks) * 2 * model.tokens**2 * model.dim
    return sum(p.numel() for p in model.parameters()), int(total)


class Data:
    SPLIT_SEED = 2026

    def __init__(self, name, root, device, smoke):
        self.classes = int(name.removeprefix("cifar"))
        self.device = device
        generator = torch.Generator().manual_seed(self.SPLIT_SEED)
        if smoke:
            def fake(n):
                return torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8,
                                     generator=generator), torch.arange(n) % self.classes

            self.splits = {"fit": fake(32), "cal": fake(16), "val": fake(16), "test": fake(16)}
        else:
            from torchvision.datasets import CIFAR10, CIFAR100

            cls = CIFAR10 if name == "cifar10" else CIFAR100
            source = cls(str(root), train=True, download=True)
            target = cls(str(root), train=False, download=True)
            x, y = self.tensors(source)
            order = torch.randperm(len(y), generator=generator)
            self.splits = {
                "fit": (x[order[10000:]], y[order[10000:]]),
                "cal": (x[order[:5000]], y[order[:5000]]),
                "val": (x[order[5000:10000]], y[order[5000:10000]]),
                "test": self.tensors(target),
            }
        cal_y = self.splits["cal"][1]
        per_class = max(1, 512 // self.classes)
        indices = []
        for label in range(self.classes):
            valid = torch.where(cal_y == label)[0]
            indices.append(valid[torch.randperm(len(valid), generator=generator)[:per_class]])
        self.cal_ids = torch.cat(indices)
        val_y = self.splits["val"][1]
        self.sensitivity_ids = torch.randperm(len(val_y), generator=generator)[:1000]
        mean, std = ((.4914, .4822, .4465), (.2470, .2435, .2616))
        if name == "cifar100":
            mean, std = ((.5071, .4867, .4408), (.2675, .2565, .2761))
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @staticmethod
    def tensors(source):
        return torch.from_numpy(source.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(source.targets)

    def batch(self, split, ids, augment=False):
        x, y = self.splits[split]
        x = (x[ids].to(self.device).float() / 255 - self.mean) / self.std
        if augment:
            padded = F.pad(x, (4, 4, 4, 4))
            n = len(x)
            shifts = torch.randint(0, 9, (n, 2), device=self.device)
            coords = torch.arange(32, device=self.device)
            yy = coords[None, :, None] + shifts[:, 0, None, None]
            xx = coords[None, None, :] + shifts[:, 1, None, None]
            x = padded.permute(0, 2, 3, 1)[
                torch.arange(n, device=self.device)[:, None, None], yy, xx
            ].permute(0, 3, 1, 2)
            flip = torch.rand(n, device=self.device) < .5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x.contiguous(), y[ids].to(self.device)

    @torch.no_grad()
    def accuracy(self, model, split, batch_size, ids=None):
        model.eval()
        ids = torch.arange(len(self.splits[split][1])) if ids is None else ids
        correct = torch.zeros((), device=self.device, dtype=torch.int64)
        for batch_ids in ids.split(batch_size):
            x, y = self.batch(split, batch_ids)
            correct += (model(x).argmax(1) == y).sum()
        return float(correct) / len(ids)


VARIANTS = ("raw", "centered", "l2_centered", "centered_l2", "correlation", "sigma")


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def entropy_rank(spectrum):
    positive = spectrum[spectrum > 0]
    if not len(positive):
        return 0.0
    p = positive / positive.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def rank_variants(rows, variants):
    x = rows.double()
    centered = x - x.mean(0)
    eig_by_preprocessing = {}
    result = {}
    for name in variants:
        matrix_name = "centered" if name == "sigma" else name
        if matrix_name not in eig_by_preprocessing:
            if name == "raw":
                z = x
            elif name == "l2_centered":
                z = F.normalize(x, dim=1)
                z = z - z.mean(0)
            elif name == "centered_l2":
                z = F.normalize(centered, dim=1)
            elif name == "correlation":
                z = centered / centered.square().mean(0).sqrt().clamp_min(1e-12)
            else:
                z = centered
            eig_by_preprocessing[matrix_name] = torch.linalg.eigvalsh(
                z.T @ z / max(1, len(z) - 1)).clamp_min(0)
        eig = eig_by_preprocessing[matrix_name]
        result[name] = entropy_rank(eig.sqrt() if name == "sigma" else eig)
    return result


@torch.no_grad()
def sample_embeddings(model, data):
    """Eight fixed, randomly sampled positions per calibration image and block."""
    model.eval()
    layers = [[] for _ in model.blocks]
    batch_number = 0

    def collect(i, activation):
        if activation.ndim == 4:
            activation = activation.flatten(2).transpose(1, 2)
        batch, positions, _ = activation.shape
        rng = torch.Generator().manual_seed(2026000 + i * 1000 + batch_number)
        indices = torch.rand(batch, positions, generator=rng).argsort(1)[:, :min(8, positions)]
        sampled = activation[torch.arange(batch, device=activation.device)[:, None],
                             indices.to(activation.device)]
        layers[i].append(sampled.float().cpu().flatten(0, 1))

    handles = [layer.register_forward_pre_hook(lambda m, args, i=i: collect(i, args[0]))
               for i, layer in enumerate(outgoing(model))]
    try:
        for batch_number, ids in enumerate(data.cal_ids.split(64)):
            x, _ = data.batch("cal", ids)
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return [torch.cat(layer) for layer in layers]


def taylor_scores(model, data):
    model.eval()
    scores = [torch.zeros(layer.weight.shape[0], device=data.device) for layer in incoming(model)]

    def attach(i, activation):
        def accumulate(grad):
            product = activation.detach() * grad.detach()
            per_image = product.sum((2, 3)) if product.ndim == 4 else product.sum(1)
            scores[i].add_(per_image.abs().sum(0))

        activation.register_hook(accumulate)

    handles = [layer.register_forward_pre_hook(lambda m, args, i=i: attach(i, args[0]))
               for i, layer in enumerate(outgoing(model))]
    try:
        for ids in data.cal_ids.split(32):
            x, y = data.batch("cal", ids)
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y, reduction="sum").backward()
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
    return [score.detach().cpu() / len(data.cal_ids) for score in scores]


@torch.no_grad()
def hrank_scores(model, data):
    """Mean spatial matrix rank per channel, as in the original CNN comparison."""
    model.eval()
    totals = [torch.zeros(layer.weight.shape[0]) for layer in incoming(model)]

    def accumulate(i, maps):
        totals[i].add_(torch.linalg.matrix_rank(maps.float().cpu()).sum(0))

    handles = [layer.register_forward_pre_hook(lambda m, args, i=i: accumulate(i, args[0]))
               for i, layer in enumerate(outgoing(model))]
    rng = torch.Generator().manual_seed(2027)
    sample = data.cal_ids[torch.randperm(len(data.cal_ids), generator=rng)[:128]]
    try:
        for ids in sample.split(8):
            x, _ = data.batch("cal", ids)
            model(x)
    finally:
        for handle in handles:
            handle.remove()
    return [total / len(sample) for total in totals]


class Resource:
    """The width-dependent cost is affine for the chosen inner layers."""
    def __init__(self, experiment, dataset):
        self.caps = np.array(experiment.caps, dtype=np.int64)
        self.align = experiment.align
        self.floor = np.full_like(self.caps, self.align)
        model = experiment.model(dataset, self.caps.tolist(), device="cpu")
        self.full = np.array(measure_size(model), dtype=np.int64)
        columns = []
        for i in range(len(self.caps)):
            widths = self.caps.copy()
            widths[i] -= 1
            narrower = experiment.model(dataset, widths.tolist(), device="cpu")
            columns.append(self.full - np.array(measure_size(narrower)))
        self.cost = np.stack(columns, axis=1)
        self.fixed = self.full - self.cost @ self.caps

    def size(self, widths):
        return self.fixed + self.cost @ widths

    def direct(self, ranks):
        widths = np.ceil(np.array(ranks) / self.align - 1e-10).astype(np.int64) * self.align
        return tuple(np.clip(widths, self.floor, self.caps).tolist())

    def fit(self, caps, *, profile=None, scores=None):
        limit = np.array(caps, dtype=np.int64)
        if np.any(self.size(self.floor) > limit):
            raise ValueError(f"Budget {caps} is below the minimum architecture.")
        widths = self.floor.copy()
        if profile is not None:
            profile = np.maximum(np.array(profile), 1e-8)
            # Find the largest proportional scale that fits all active caps.
            lo, hi = 0., float(np.max(self.caps / profile) * 2)
            for _ in range(50):
                mid = (lo + hi) / 2
                proposed = np.clip(np.floor(profile * mid / self.align) * self.align,
                                   self.floor, self.caps).astype(np.int64)
                if np.all(self.size(proposed) <= limit):
                    widths, lo = proposed, mid
                else:
                    hi = mid
        else:
            scores = [torch.sort(s, descending=True).values.numpy() for s in scores]
        while True:
            remaining = limit - self.size(widths)
            can_add = np.flatnonzero(
                (widths + self.align <= self.caps) &
                np.all(self.cost * self.align <= remaining[:, None], axis=0))
            if not len(can_add):
                return tuple(widths.tolist())
            if profile is not None:
                i = min(can_add, key=lambda j: (widths[j] + self.align) / profile[j])
            else:
                i = max(can_add, key=lambda j: float(scores[j][widths[j]:widths[j]+self.align].sum()))
            widths[i] += self.align


class Experiment:
    def __init__(self, arch, output, data_root, smoke):
        self.arch = arch
        self.output = output / arch
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoints = self.output / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not smoke and self.device.type != "cuda":
            raise RuntimeError("Полный прогон требует CUDA GPU. Для проверки кода используйте SMOKE=True.")
        self.smoke = smoke
        self.seeds = [0] if smoke else [0, 1, 2]
        self.batch_size = 16 if smoke else 256
        self.align = 2 if smoke else 8
        self.rounds = 3 if smoke else 5
        self.stages = (8, 16, 24, 32) if smoke else (64, 128, 256, 512)
        self.dim, self.depth, self.heads, self.hidden, self.patch = (
            (24, 3, 3, 128, 8) if smoke else (192, 12, 3, 768, 4))
        self.caps = (tuple(w for w in self.stages for _ in range(2)) if arch == "resnet18"
                     else (self.hidden,) * self.depth)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        if self.device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.data = {name: Data(name, data_root, self.device, smoke) for name in ("cifar10", "cifar100")}
        self.resource = {name: Resource(self, name) for name in self.data}
        self.rows, self.iterations, self.spectra, self.sensitivity, self.pairs = [], [], [], [], []
        self.plan = self.make_plan()
        self.epochs = self.plan["epochs"]
        self.batch_size = self.plan["batch_size"]
        self.protocol = self.plan["protocol"]
        self.jobs = {}

    def model(self, dataset, widths, ranks=None, device=None):
        classes = self.data[dataset].classes
        if self.arch == "resnet18":
            model = ResNet18(widths, classes, self.stages, ranks)
        else:
            model = ViT(widths, classes, self.dim, self.heads, self.patch, ranks)
        return model.to(self.device if device is None else device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def amp(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    def optimizer(self, model, fine_tune=False):
        if self.arch == "resnet18":
            lr = .01 if fine_tune else .1
            return torch.optim.SGD(model.parameters(), lr=lr, momentum=.9,
                                   nesterov=True, weight_decay=5e-4)
        lr = 1e-4 if fine_tune else 1e-3
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05)

    def step(self, model, optimizer, scaler, x, y, slimming=False):
        optimizer.zero_grad(set_to_none=True)
        with self.amp():
            loss = F.cross_entropy(model(x), y)
        if slimming:
            loss = loss + 1e-4 * sum(block.bn1.weight.abs().sum() for block in model.blocks)
        scaler.scale(loss).backward()
        if self.arch == "vit":
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()

    def scaler(self):
        return torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda" and self.dtype == torch.float16)

    def probe(self, batch_size):
        model = self.model("cifar10", self.caps).train()
        opt, scaler = self.optimizer(model), self.scaler()
        data = self.data["cifar10"]
        durations = []
        for i in range(15):
            ids = torch.arange(i * batch_size, (i + 1) * batch_size)
            self.sync()
            tick = time.monotonic()
            self.step(model, opt, scaler, *data.batch("fit", ids, augment=True),
                      slimming=self.arch == "resnet18")
            self.sync()
            if i >= 4:
                durations.append(time.monotonic() - tick)
        return float(np.quantile(durations, .8))

    def make_plan(self):
        path = self.output / "plan.json"
        protocol = {
            "sha256": source_hash(),
            "smoke": self.smoke, "seeds": self.seeds, "arch": self.arch,
            "cifar": ["cifar10", "cifar100"], "rounds": self.rounds,
            "device": torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu",
            "torch": str(torch.__version__), "amp": str(self.dtype) if self.device.type == "cuda" else "off",
        }
        if path.exists():
            plan = read_json(path)
            if plan["protocol"] != protocol:
                raise RuntimeError("Сохранённый план относится к другому коду, устройству или режиму.")
            return plan
        if self.smoke:
            plan = {"epochs": 1, "batch_size": self.batch_size, "protocol": protocol}
        else:
            budget = read_json(self.output.parent / "budget.json")
            deadline = budget["models"][self.arch]["deadline"]
            while True:
                try:
                    step_s = self.probe(self.batch_size)
                    break
                except torch.OutOfMemoryError:
                    if self.batch_size <= 64:
                        raise
                torch.cuda.empty_cache()
                self.batch_size //= 2
            epoch_s = step_s * math.ceil(40000 / self.batch_size)
            # Both: full teacher, direct rounds, seven normalization arms, three new
            # factorization arms, four transfer runs and 10+5 fine-tuning epochs.
            # ResNet has a sparse teacher and 3×7 direct controls. ViT's affine
            # param/MAC relationship makes the five controls identical across ceilings.
            teachers = 2 if self.arch == "resnet18" else 1
            direct_controls = 3 * 7 if self.arch == "resnet18" else 5
            scratch_per_seed = teachers + self.rounds + direct_controls + 7 + 3 + 4
            ft_epochs_per_seed = 15
            diagnostic_s = (22 if self.arch == "resnet18" else 25) * 60
            tiers = (30, 25, 20, 15, 12) if self.arch == "resnet18" else (100, 85, 70, 55, 40)
            # Full-width cost for every job, including narrow nets, plus a margin.
            # Do not revise epochs or drop comparison arms mid-series.
            estimates = {e: round(1.25 * len(self.seeds) * epoch_s *
                         (scratch_per_seed * e + ft_epochs_per_seed) + diagnostic_s, 2) for e in tiers}
            available = deadline - time.time()
            feasible = [e for e in tiers if estimates[e] < available]
            plan = {"epochs": max(feasible) if feasible else None, "batch_size": self.batch_size,
                    "probe_step_seconds_p80": step_s, "full_epoch_seconds": epoch_s,
                    "estimated_seconds_by_epochs": estimates, "available_seconds": round(available, 2),
                    "scratch_jobs_upper_per_seed": scratch_per_seed, "protocol": protocol}
            if not feasible:
                write_json(self.output / "preflight_rejected.json", plan)
                raise RuntimeError(f"Минимальный рецепт не помещается в отведённое время: {plan}")
        write_json(path, plan)
        (self.output / "preflight_rejected.json").unlink(missing_ok=True)
        print(f"PLAN {self.arch}: {plan}", flush=True)
        return plan

    @staticmethod
    def job_id(spec):
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]

    def load(self, job):
        spec = job["spec"]
        model = self.model(spec["dataset"], spec["widths"], spec["ranks"])
        state = torch.load(self.checkpoints / f"{job['id']}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.eval()

    @torch.no_grad()
    def initialize_from_teacher(self, model, parent, init, selection):
        teacher = self.load(parent)
        state = teacher.state_dict()
        if init == "svd":
            name = "conv2" if self.arch == "resnet18" else "fc2"
            for i, (left, right) in enumerate(outgoing(model)):
                prefix = f"blocks.{i}.{name}."
                weight = state.pop(prefix + "weight").float().cpu().flatten(1)
                rank = left.weight.shape[0]
                u, s, vh = torch.linalg.svd(weight, full_matrices=False)
                scale = s[:rank].sqrt()
                state[prefix + "0.weight"] = (scale[:, None] * vh[:rank]).reshape_as(left.weight)
                state[prefix + "1.weight"] = (u[:, :rank] * scale).reshape_as(right.weight)
                if right.bias is not None:
                    state[prefix + "1.bias"] = state.pop(prefix + "bias")
        else:
            widths = [layer.weight.shape[0] for layer in incoming(model)]
            for i, (score, width) in enumerate(zip(selection, widths)):
                idx = score.argsort(descending=True, stable=True)[:width].sort().values.to(self.device)
                prefix = f"blocks.{i}."
                if self.arch == "resnet18":
                    state[prefix + "conv1.weight"] = state[prefix + "conv1.weight"][idx]
                    for attr in ("weight", "bias", "running_mean", "running_var"):
                        state[prefix + "bn1." + attr] = state[prefix + "bn1." + attr][idx]
                    state[prefix + "conv2.weight"] = state[prefix + "conv2.weight"][:, idx]
                else:
                    state[prefix + "fc1.weight"] = state[prefix + "fc1.weight"][idx]
                    state[prefix + "fc1.bias"] = state[prefix + "fc1.bias"][idx]
                    state[prefix + "fc2.weight"] = state[prefix + "fc2.weight"][:, idx]
        model.load_state_dict(state, strict=True)
        if self.arch == "resnet18":
            # Recalibrate BN on fitting data before fine-tuning.
            norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
            for layer in norms:
                layer.reset_running_stats()
                layer.momentum = None
            model.train()
            n = min(2048, len(self.data[parent["spec"]["dataset"]].splits["fit"][1]))
            for ids in torch.arange(n).split(64):
                x, _ = self.data[parent["spec"]["dataset"]].batch("fit", ids)
                model(x)
            for layer in norms:
                layer.momentum = .1

    def train(self, dataset, widths, seed, *, ranks=None, slimming=False, init=None,
              parent=None, selection=None):
        epochs = self.epochs if init is None else (1 if self.smoke else 5 if init == "svd" else 10)
        spec = {"dataset": dataset, "widths": list(widths), "ranks": ranks, "epochs": epochs,
                "seed": seed, "slimming": slimming, "init": init, "parent": parent["id"] if parent else None}
        job_id = self.job_id(spec)
        manifest = self.checkpoints / f"{job_id}.json"
        weights = self.checkpoints / f"{job_id}.pt"
        progress = self.checkpoints / f"{job_id}.progress.pt"
        if job_id in self.jobs:
            return self.jobs[job_id]
        if manifest.exists() and weights.exists():
            job = read_json(manifest)
            self.jobs[job_id] = job
            return job

        seed_all(seed)
        model = self.model(dataset, widths, ranks)
        if parent is not None and not progress.exists():
            self.initialize_from_teacher(model, parent, init, selection)
        opt, scaler = self.optimizer(model, fine_tune=init is not None), self.scaler()
        data = self.data[dataset]
        steps_per_epoch = math.ceil(len(data.splits["fit"][1]) / self.batch_size)
        total_steps = steps_per_epoch * epochs
        warmup_steps = max(1, int(.05 * total_steps))

        def multiplier(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            fraction = min(1., (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return .01 + .99 * .5 * (1 + math.cos(math.pi * fraction))

        schedule = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
        start_epoch, seconds = 0, 0.
        if progress.exists():
            saved = torch.load(progress, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            start_epoch, seconds = saved["epoch"], saved["seconds"]
            del saved
        print(f"TRAIN {self.arch} {dataset} seed={seed} {job_id} widths={list(widths)} "
              f"epochs={start_epoch}/{epochs} init={init} slimming={slimming}", flush=True)
        for epoch in range(start_epoch, epochs):
            # A fresh deterministic RNG per epoch lets an interrupted job resume
            # without depending on the order in which other jobs ran.
            seed_all(100_000 + seed * 1000 + epoch)
            model.train()
            tick = time.monotonic()
            ids = torch.randperm(len(data.splits["fit"][1]))
            for idx in ids.split(self.batch_size):
                self.step(model, opt, scaler, *data.batch("fit", idx, augment=True), slimming)
                schedule.step()
            self.sync()
            seconds += time.monotonic() - tick
            if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                atomic_file(progress, lambda p: torch.save(
                    {"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": schedule.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch + 1, "seconds": seconds}, p))
                print(f"  {epoch+1}/{epochs} epochs, training {seconds:.1f} s", flush=True)

        # Validation can be exported after each arm. Official test is deferred
        # until the architecture manifest for this model has been frozen.
        validation = data.accuracy(model, "val", min(self.batch_size, 128))
        params, macs = measure_size(model)
        if ranks is None:
            assert (params, macs) == tuple(self.resource[dataset].size(widths))
        job = {"id": job_id, "spec": spec, "validation_accuracy": validation,
               "params": params, "macs": macs, "training_seconds": seconds}
        atomic_file(weights, lambda p: torch.save(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}, p))
        write_json(manifest, job)
        progress.unlink(missing_ok=True)
        self.jobs[job_id] = job
        return job

    def ranks(self, job, variants=("centered",)):
        path = self.checkpoints / f"{job['id']}.erank.json"
        cached = read_json(path) if path.exists() else {}
        missing = [name for name in variants if name not in cached]
        if missing:
            model = self.load(job)
            embeds = sample_embeddings(model, self.data[job["spec"]["dataset"]])
            blocks = [rank_variants(x, missing) for x in embeds]
            cached.update({name: [block[name] for block in blocks] for name in missing})
            write_json(path, cached)
        return {name: cached[name] for name in variants}

    def scores(self, teacher, seed, sparse=None):
        model = self.load(teacher)
        taylor = taylor_scores(model, self.data[teacher["spec"]["dataset"]])
        rng = torch.Generator().manual_seed(7362 + seed)
        scores = {key: [] for key in ("random", "l1", "l2", "taylor")}
        for layer, t in zip(incoming(model), taylor):
            weight = layer.weight.detach().flatten(1).cpu()
            scores["random"].append(torch.rand(len(weight), generator=rng))
            scores["l1"].append(weight.norm(p=1, dim=1))
            scores["l2"].append(weight.norm(p=2, dim=1))
            scores["taylor"].append(t / t.norm().clamp_min(1e-12))
        if sparse is not None:
            scores["hrank"] = hrank_scores(model, self.data[teacher["spec"]["dataset"]])
            sparse_model = self.load(sparse)
            scores["slimming"] = [block.bn1.weight.detach().abs().cpu()
                                   for block in sparse_model.blocks]
        return scores

    def record(self, group, method, job, limit=None):
        spec = job["spec"]
        caps = self.resource[spec["dataset"]].full
        params, macs = job["params"], job["macs"]
        cp, cm = limit if limit is not None else (None, None)
        if cp is not None:
            assert params <= cp
        if cm is not None:
            assert macs <= cm
        row = {"group": group, "method": method, "dataset": spec["dataset"], "seed": spec["seed"],
               "job_id": job["id"], "widths": spec["widths"], "ranks": spec["ranks"],
               "epochs": spec["epochs"], "params": params, "macs": macs, "gflops_approx": 2 * macs / 1e9,
               "params_fraction": params / int(caps[0]), "macs_fraction": macs / int(caps[1]),
               "params_cap": cp, "macs_cap": cm, "params_slack": None if cp is None else cp - params,
               "macs_slack": None if cm is None else cm - macs,
               "validation_accuracy": job["validation_accuracy"],
               "training_seconds": job["training_seconds"]}
        self.rows.append(row)
        write_csv(self.output / "architectures.csv", self.rows)
        return row

    def compare(self, group, candidate, reference):
        pair = (group, candidate, reference)
        if pair not in self.pairs:
            self.pairs.append(pair)

    def iterate(self, teacher, seed, ranks):
        dataset = "cifar10"
        resource = self.resource[dataset]
        job = teacher
        previous = None
        widths_seen = set()
        first = None
        for round_index in range(self.rounds + 1):
            if round_index:
                ranks = self.ranks(job)["centered"]
            widths = tuple(job["spec"]["widths"])
            next_widths = resource.direct(ranks)
            width_fixed = next_widths == widths
            movement = None if previous is None else float(np.max(
                np.abs(np.array(ranks) - previous) / np.maximum(np.abs(previous), 1e-8)))
            if width_fixed:
                status = "floor_saturation" if all(w == self.align for w in widths) else "width_fixed"
            elif next_widths in widths_seen:
                status = "cycle"
            elif round_index == self.rounds:
                status = "round_limit"
            else:
                status = "continue"
            self.iterations.append({
                "seed": seed, "round": round_index, "job_id": job["id"], "widths": widths,
                "erank": ranks, "next_widths": next_widths, "max_relative_erank_change": movement,
                "rank_within_1pct_of_previous": movement is not None and movement <= .01,
                "blocks_at_floor": sum(w == self.align for w in widths), "status": status,
                "width_fixed": width_fixed, "val_accuracy": job["validation_accuracy"],
                "params": job["params"], "macs": job["macs"],
            })
            self.record("iteration", f"round_{round_index}", job)
            write_csv(self.output / "iterations.csv", self.iterations)
            if round_index == 1:
                first = job
            if status != "continue":
                break
            widths_seen.add(widths)
            previous = np.array(ranks)
            job = self.train(dataset, next_widths, seed)
        # If round 0 is already fixed, it is also the direct architecture.
        return first if first is not None else teacher

    def direct_benchmarks(self, direct, seed, scores):
        dataset = "cifar10"
        resource = self.resource[dataset]
        p, m = direct["params"], direct["macs"]
        full_p, full_m = map(int, resource.full)
        for measure, limit, active in [
            ("params", (p, full_m), (p, None)),
            ("macs", (full_p, m), (None, m)),
            ("joint", (p, m), (p, m)),
        ]:
            group = f"direct_{measure}"
            self.record(group, "erank_x1", direct, active)
            uniform = self.train(dataset, resource.fit(limit, profile=self.caps), seed)
            self.record(group, "uniform", uniform, active)
            self.compare(group, "erank_x1", "uniform")
            for method, channel_scores in scores.items():
                job = self.train(dataset, resource.fit(limit, scores=channel_scores), seed)
                self.record(group, method, job, active)
                self.compare(group, "erank_x1", method)

    def transfer(self, source_ranks, seed):
        dataset = "cifar100"
        resource = self.resource[dataset]
        teacher = self.train(dataset, self.caps, seed)
        target_ranks = self.ranks(teacher)["centered"]
        baseline = self.record("transfer", "full_cifar100", teacher)
        fraction = .25 if self.arch == "resnet18" else .50
        p_cap = int(baseline["params"] * fraction)
        for method, profile in [("from_cifar10", source_ranks),
                                ("from_cifar100", target_ranks), ("uniform", self.caps)]:
            widths = resource.fit((p_cap, int(resource.full[1])), profile=profile)
            self.record("transfer", method, self.train(dataset, widths, seed), (p_cap, None))
        self.compare("transfer", "from_cifar10", "from_cifar100")
        self.compare("transfer", "from_cifar10", "uniform")
        self.compare("transfer", "from_cifar100", "uniform")

    def normalization_comparison(self, teacher, seed, profiles):
        dataset = "cifar10"
        resource = self.resource[dataset]
        p_cap = teacher["params"] // 2
        for name, profile in list(profiles.items()) + [("uniform", self.caps)]:
            widths = resource.fit((p_cap, teacher["macs"]), profile=profile)
            self.record("normalization", name, self.train(dataset, widths, seed), (p_cap, None))
            if name != "uniform":
                self.compare("normalization", name, "uniform")
            if name not in ("uniform", "centered"):
                self.compare("normalization", name, "centered")
            if name == "uniform":
                continue
            for i, (rank, width) in enumerate(zip(profile, widths)):
                self.spectra.append({"seed": seed, "block": i + 1, "variant": name,
                                     "rank": rank, "allocated_width": width})
        write_csv(self.output / "normalization_ranks.csv", self.spectra)

    def factorization_comparison(self, teacher, seed, profile):
        dataset = "cifar10"
        resource = self.resource[dataset]
        if self.arch == "resnet18":
            # conv2 unfolds to [out_channels, in_channels × 3 × 3].
            dimensions = [(9 * width, self.stages[i // 2]) for i, width in enumerate(self.caps)]
        else:
            dimensions = [(width, self.dim) for width in self.caps]
        ranks = []
        for erank, (in_features, out_features) in zip(profile, dimensions, strict=True):
            # r(in+out) < in*out; the original output bias is unchanged.
            max_saving_rank = (in_features * out_features - 1) // (in_features + out_features)
            ranks.append(max(1, min(math.ceil(erank), in_features, out_features, max_saving_rank)))
        self.record("factorization", "full", teacher)
        factor = self.train(dataset, self.caps, seed, ranks=ranks)
        assert factor["params"] < teacher["params"] and factor["macs"] < teacher["macs"]
        self.record("factorization", "erank_factor_scratch", factor)
        quarter = self.train(dataset, resource.direct([width * .25 for width in self.caps]), seed)
        self.record("factorization", "uniform_width_quarter", quarter)
        matched = self.train(dataset, resource.fit(
            (factor["params"], teacher["macs"]), profile=self.caps), seed)
        self.record("factorization", "uniform_at_factor_params", matched, (factor["params"], None))
        ft = self.train(dataset, self.caps, seed, ranks=ranks, init="svd", parent=teacher)
        self.record("factorization", "svd_init_ft", ft)
        for candidate, reference in [
            ("erank_factor_scratch", "full"), ("uniform_width_quarter", "full"),
            ("erank_factor_scratch", "uniform_at_factor_params"),
            ("erank_factor_scratch", "uniform_width_quarter"),
            ("svd_init_ft", "erank_factor_scratch"),
        ]:
            self.compare("factorization", candidate, reference)

    @torch.no_grad()
    def local_sensitivity(self, teacher, seed, profiles, scores):
        data = self.data["cifar10"]
        model = self.load(teacher)
        baseline = data.accuracy(model, "val", min(self.batch_size, 128), data.sensitivity_ids)
        for layer_index, layer in enumerate(outgoing(model)):
            width = self.caps[layer_index]
            for fraction in (.25, .50, .75):
                keep = max(1, round(width * fraction))
                for method in ("l2", "taylor", "random"):
                    ids = scores[method][layer_index].argsort(descending=True, stable=True)[:keep]
                    mask = torch.zeros(width, device=self.device)
                    mask[ids.to(self.device)] = 1
                    if self.arch == "resnet18":
                        mask = mask.view(1, width, 1, 1)
                    handle = layer.register_forward_pre_hook(lambda m, args: (args[0] * mask,))
                    try:
                        acc = data.accuracy(model, "val", min(self.batch_size, 128),
                                            data.sensitivity_ids)
                    finally:
                        handle.remove()
                    row = {"seed": seed, "block": layer_index + 1, "method": method,
                           "kept_fraction": keep / width, "channels_kept": keep, "width": width,
                           "baseline_val_accuracy": baseline, "val_accuracy": acc,
                           "drop_pp": 100 * (baseline - acc)}
                    row.update({f"erank_{name}": v[layer_index] for name, v in profiles.items()})
                    self.sensitivity.append(row)
        write_csv(self.output / "sensitivity.csv", self.sensitivity)

    @torch.no_grad()
    def latency(self, job):
        if self.smoke:
            return {}
        model = self.load(job)
        rng = torch.Generator().manual_seed(11)
        results = {}
        for size in (1, 32):
            x = torch.randn(size, 3, 32, 32, generator=rng).to(self.device)
            with self.amp():
                for _ in range(8):
                    model(x)
                self.sync()
                samples = []
                for _ in range(20):
                    tick = time.perf_counter()
                    model(x)
                    self.sync()
                    samples.append(1000 * (time.perf_counter() - tick))
            results[f"latency_b{size}_ms"] = float(np.median(samples))
        return results

    def evaluate_all(self):
        write_json(self.output / "frozen_architectures.json",
                   {"jobs": self.rows, "planned_pairs": self.pairs})
        tests_path = self.output / "test_progress.json"
        tests = read_json(tests_path) if tests_path.exists() else {}
        # Report latency for seed 0 on the main direct/ablation comparisons.
        timed = {row["job_id"] for row in self.rows if row["seed"] == 0 and
                 row["group"] in ("direct_joint", "factorization")}
        for row in self.rows:
            job_id = row["job_id"]
            if job_id not in tests:
                job = self.jobs[job_id]
                model = self.load(job)
                accuracy = self.data[row["dataset"]].accuracy(model, "test", min(self.batch_size, 128))
                del model
                tests[job_id] = {"test_accuracy": accuracy}
                if job_id in timed:
                    tests[job_id].update(self.latency(job))
                write_json(tests_path, tests)
            row.update(tests[job_id])
        write_csv(self.output / "results.csv", self.rows)
        for row in self.iterations:
            row["test_accuracy"] = tests[row["job_id"]]["test_accuracy"]
        write_csv(self.output / "iterations.csv", self.iterations)
        self.summarize()

    def summarize(self):
        summary = []
        rows_by_key = {}
        for row in self.rows:
            rows_by_key.setdefault((row["group"], row["method"]), {})[row["seed"]] = row
        for (group, method), by_seed in rows_by_key.items():
            rows = list(by_seed.values())
            acc = np.array([r["test_accuracy"] * 100 for r in rows])
            summary.append({"group": group, "method": method, "dataset": rows[0]["dataset"],
                            "n": len(acc), "test_accuracy_mean_pct": float(acc.mean()),
                            "test_accuracy_sd_pp": float(acc.std(ddof=1)) if len(acc) > 1 else None,
                            "params_mean": float(np.mean([r["params"] for r in rows])),
                            "macs_mean": float(np.mean([r["macs"] for r in rows]))})
        write_csv(self.output / "summary.csv", summary)
        pair_rows = []
        for group, candidate, reference in self.pairs:
            a, b = rows_by_key[(group, candidate)], rows_by_key[(group, reference)]
            assert set(a) == set(b) == set(self.seeds)
            deltas = np.array([100 * (a[s]["test_accuracy"] - b[s]["test_accuracy"])
                               for s in self.seeds])
            mean = float(deltas.mean())
            # Full run: Student t_{0.975,2}. Smoke has a single seed.
            margin = 4.302653 * float(deltas.std(ddof=1)) / math.sqrt(3) if len(deltas) == 3 else None
            pair_rows.append({"group": group, "candidate": candidate, "reference": reference,
                              "n": len(deltas), "delta_seed_pp": deltas.tolist(),
                              "delta_mean_pp": mean, "wins": int((deltas > 1e-9).sum()),
                              "identical_jobs_all_seeds": all(a[s]["job_id"] == b[s]["job_id"]
                                                             for s in self.seeds),
                              "ci95_low_pp": None if margin is None else mean - margin,
                              "ci95_high_pp": None if margin is None else mean + margin})
        write_csv(self.output / "paired.csv", pair_rows)
        if self.sensitivity:
            sensitivity_correlations(self.output / "sensitivity_rho.csv", self.sensitivity)

    def run(self):
        start = time.monotonic()
        for seed in self.seeds:
            teacher = self.train("cifar10", self.caps, seed)
            sparse = self.train("cifar10", self.caps, seed, slimming=True) if self.arch == "resnet18" else None
            profiles = self.ranks(teacher, VARIANTS)
            scores = self.scores(teacher, seed, sparse)
            direct = self.iterate(teacher, seed, profiles["centered"])
            self.direct_benchmarks(direct, seed, scores)
            ft = self.train("cifar10", direct["spec"]["widths"], seed,
                            init="taylor_cut", parent=teacher, selection=scores["taylor"])
            for method, job in (("full", teacher), ("erank_x1", direct), ("taylor_cut_ft", ft)):
                self.record("direct_quality", method, job)
            self.compare("direct_quality", "erank_x1", "full")
            self.compare("direct_quality", "taylor_cut_ft", "erank_x1")
            self.normalization_comparison(teacher, seed, profiles)
            self.factorization_comparison(teacher, seed, profiles["centered"])
            self.local_sensitivity(teacher, seed, profiles, scores)
            self.transfer(profiles["centered"], seed)
        self.evaluate_all()
        budget = read_json(self.output.parent / "budget.json")
        now = time.time()
        write_json(self.output / "status.json",
                   {"status": "complete", "arch": self.arch, "seeds": self.seeds,
                    "epochs": self.epochs, "smoke": self.smoke, "unique_jobs": len(self.jobs),
                    "elapsed_experiments_seconds": round(time.monotonic() - start, 2),
                    "wall_since_model_start_seconds": round(now - budget["models"][self.arch]["started_at"], 2),
                    "wall_since_suite_start_seconds": round(now - budget["started_at"], 2)})
        print(f"COMPLETE {self.arch}: {len(self.jobs)} unique jobs; {self.output}", flush=True)


def sensitivity_correlations(path, rows):
    def average_ranks(data):
        _, group, count = np.unique(data, return_inverse=True, return_counts=True)
        return (count.cumsum() - (count + 1) / 2)[group]

    grouped = {}
    for row in rows:
        key = (row["seed"], row["method"], row["kept_fraction"])
        grouped.setdefault(key, []).append(row)
    output = []
    for (seed, method, fraction), items in grouped.items():
        target = average_ranks([r["drop_pp"] for r in items])
        for variant in VARIANTS:
            raw = [r[f"erank_{variant}"] for r in items]
            relative = [value / r["width"] for value, r in zip(raw, items, strict=True)]
            for scale, values in (("absolute", raw), ("relative_to_width", relative)):
                rank = average_ranks(values)
                rho = float(np.corrcoef(rank, target)[0, 1]) if np.ptp(rank) and np.ptp(target) else None
                output.append({"seed": seed, "method": method, "kept_fraction": fraction,
                               "variant": variant, "rank_scale": scale, "rho_erank_vs_drop": rho})
    write_csv(path, output)


def worker(arch, output, data, smoke):
    budget = read_json(output / "budget.json")
    deadline = min(budget["deadline"], budget["models"][arch]["deadline"])
    if time.time() >= deadline or not (output / ".active").is_dir():
        raise RuntimeError("Используйте launch, чтобы запустить worker с общим таймером.")
    write_json(output / arch / "status.json", {"status": "running", "arch": arch, "smoke": smoke})
    Experiment(arch, output, data, smoke).run()


if __name__ == "__main__":
    cli()
