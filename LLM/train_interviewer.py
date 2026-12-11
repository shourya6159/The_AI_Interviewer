#!/usr/bin/env python3
"""
Tiny context-conditioned n-gram interview-question model for ESP32-S3 (architecture v2).

Per output word the model sees:
  * n-gram window : the last (N-1) generated words (word embeddings)
  * pooled context: sum-pooled embeddings of [intro] [question 1] [answer 1], scaled by 1/sqrt(count)
  * stage         : 0 = ask question 1 (intro only) | 1 = ask question 2 (intro + q1 + a1)
  * copy attention: a 1-head attention from the n-gram window over every context word
                    (lets the model "point at" the candidate's name / topic words)
  * sentence memory: running average of every word generated so far + the position in the sentence
                    (keeps one question in ONE template instead of mixing several; cheap on the ESP32)
Then: 1 hidden layer -> output vector (+ residual from the attended word) -> tied output embedding.
Generation uses beam search, because the data contains many equally valid question templates and
word-by-word greedy decoding blends them into broken sentences.

Mixed precision quantisation-aware training:
  --emb-bits 4  : embeddings, attention query, output projection
  --fc1-bits 2  : the large first hidden layer
The hidden size is chosen automatically so the packed model is just under --target-kb.

Sub-commands:  train | generate | export
"""
import argparse
import json
import math
import os
import random
import re
import signal
import struct
import sys
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
GROUP = 32                      # weights per quantisation scale (one fp16 scale per 32 weights)
ARCH = 2
HEADER_BYTES = 38
PUNCT = {".", ",", "?", "!"}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!]")
_STEP = {2: 0.9957, 4: 0.3352}  # optimal uniform step (in sigmas) for a Gaussian with 4 / 16 levels


# ----------------------------------------------------------------------------- text
def tokenize(text):
    return TOKEN_RE.findall(text.lower().replace("\u2019", "'"))


def ctx_tokens(text):
    return [t for t in tokenize(text) if t not in PUNCT]


def detokenize(tokens, casing=None):
    casing = casing or {}
    out, cap_next = "", True
    for t in tokens:
        t = casing.get(t, t)
        if cap_next and t not in PUNCT:
            t, cap_next = t[:1].upper() + t[1:], False
        if t in PUNCT:
            out += t
            cap_next = cap_next or t in ".?!"
        elif out:
            out += " " + t
        else:
            out = t
    return out


def build_casing(recs):
    """Learn how words are capitalised INSIDE sentences (names, NVIDIA, FPGA, I ...) so output reads naturally."""
    word_re = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)?")
    forms = {}
    for r in recs:
        for k in ("intro", "q1", "a1", "q2"):
            text = r.get(k) or ""
            for m in word_re.finditer(text):
                before = text[:m.start()].rstrip()
                if not before or before[-1] in ".?!":
                    continue                      # first word of a sentence: capital letter proves nothing
                w = m.group(0).replace("\u2019", "'")
                forms.setdefault(w.lower(), {}).setdefault(w, 0)
                forms[w.lower()][w] += 1
    casing = {}
    for low, fs in forms.items():
        best, n = max(fs.items(), key=lambda kv: kv[1])
        if best != low and n >= 3 and n >= 0.6 * sum(fs.values()):
            casing[low] = best
    return casing


# ----------------------------------------------------------------------------- data
def load_records(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{ln}: invalid JSON ({e})")
            if not r.get("intro") or not r.get("q1"):
                sys.exit(f"{path}:{ln}: every line needs at least 'intro' and 'q1'")
            if r.get("q2") and not r.get("a1"):
                sys.exit(f"{path}:{ln}: 'q2' needs 'a1' (the answer it follows)")
            recs.append(r)
    if not recs:
        sys.exit("No records found in data file.")
    return recs


def build_vocab(recs, size, min_count):
    q_counts, c_counts = Counter(), Counter()
    for r in recs:
        for k in ("q1", "q2"):
            if r.get(k):
                q_counts.update(tokenize(r[k]))
        for k in ("intro", "a1"):
            if r.get(k):
                c_counts.update(ctx_tokens(r[k]))
    room = size - len(SPECIALS)
    words = [w for w, _ in q_counts.most_common(room)]        # every question word first
    seen = set(words)
    for w, c in c_counts.most_common():                       # then frequent context words
        if len(words) >= room:
            break
        if w not in seen and c >= min_count:
            words.append(w)
            seen.add(w)
    return SPECIALS + words


def enc_ctx(text, w2i, L):
    ids = [w2i.get(t, UNK) for t in ctx_tokens(text or "")][:L]
    return ids + [PAD] * (L - len(ids))


def build_sequences(recs, w2i, ctx_len, max_q, ngram, device):
    ctx, stage, tgt = [], [], []

    def target(q):
        ids = [w2i.get(t, UNK) for t in tokenize(q)][: max_q - 1] + [EOS]
        return ids + [PAD] * (max_q - len(ids))

    for r in recs:
        ctx.append([enc_ctx(r["intro"], w2i, ctx_len), [PAD] * ctx_len, [PAD] * ctx_len])
        stage.append(0)
        tgt.append(target(r["q1"]))
        if r.get("q2"):
            ctx.append([enc_ctx(r["intro"], w2i, ctx_len),
                        enc_ctx(r["q1"], w2i, ctx_len),
                        enc_ctx(r["a1"], w2i, ctx_len)])
            stage.append(1)
            tgt.append(target(r["q2"]))

    ctx = torch.tensor(ctx, dtype=torch.long, device=device)
    stage = torch.tensor(stage, dtype=torch.long, device=device)
    tgt = torch.tensor(tgt, dtype=torch.long, device=device)
    pad = torch.full((tgt.shape[0], ngram - 1), BOS, dtype=torch.long, device=device)
    padded = torch.cat([pad, tgt], dim=1)
    win = padded.unfold(1, ngram - 1, 1)[:, : tgt.shape[1]]    # [S, T, N-1] previous words
    return {"ctx": ctx, "stage": stage, "tgt": tgt, "win": win.contiguous()}


# ----------------------------------------------------------------------------- quantisation (2 or 4 bit)
def _scale(wg, bits):
    return (1.2533 * _STEP[bits] * wg.abs().mean(dim=1, keepdim=True)).clamp_min(1e-8)


def fake_quant(w, bits):
    """2^bits uniform levels centred on zero, one scale per group of 32. Straight-through gradient."""
    half = 2 ** (bits - 1)
    shape = w.shape
    wg = w.reshape(-1, GROUP)
    s = _scale(wg, bits).detach()
    q = (torch.clamp(torch.floor(wg / s), -half, half - 1) + 0.5) * s
    return (wg + (q - wg).detach()).reshape(shape)


def to_codes(w, bits):
    """-> (uint8 codes 0..2^bits-1 flattened, fp16 scales). dequant = (code - (2^bits-1)/2) * scale"""
    half = 2 ** (bits - 1)
    wg = w.detach().float().reshape(-1, GROUP)
    s = _scale(wg, bits)
    codes = (torch.clamp(torch.floor(wg / s), -half, half - 1) + half).to(torch.uint8)
    return codes.reshape(-1), s.squeeze(1).half()


def pack_bits(codes, bits):
    if bits == 2:
        c = codes.reshape(-1, 4).to(torch.int32)
        return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).to(torch.uint8)
    if bits == 4:
        c = codes.reshape(-1, 2).to(torch.int32)
        return (c[:, 0] | (c[:, 1] << 4)).to(torch.uint8)
    raise ValueError("bits must be 2 or 4")


class QLinear(nn.Module):
    def __init__(self, i, o, bits):
        super().__init__()
        assert i % GROUP == 0, f"input size {i} must be a multiple of {GROUP}"
        self.bits = bits
        self.weight = nn.Parameter(torch.randn(o, i) / math.sqrt(i))

    def forward(self, x):
        return F.linear(x, fake_quant(self.weight, self.bits))


class QEmbedding(nn.Module):
    def __init__(self, n, d, bits):
        super().__init__()
        assert d % GROUP == 0, f"dim {d} must be a multiple of {GROUP}"
        self.bits = bits
        self.weight = nn.Parameter(torch.randn(n, d) * 0.1)

    def qweight(self):
        return fake_quant(self.weight, self.bits)

    def forward(self, ids):
        return F.embedding(ids, self.qweight())


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class InterviewLM(nn.Module):
    def __init__(self, vocab, dim, hidden, ngram, dropout=0.0, emb_bits=4, fc1_bits=2, mem=False, max_q=32):
        super().__init__()
        assert hidden % GROUP == 0, f"hidden must be a multiple of {GROUP}"
        self.ngram, self.dim, self.mem = ngram, dim, mem
        self.emb = QEmbedding(vocab, dim, emb_bits)   # n-gram words, context words, attention, output layer
        self.seg = QEmbedding(3, dim, emb_bits)       # which segment a context word came from
        self.stage = QEmbedding(2, dim, emb_bits)
        if mem:
            self.pos = QEmbedding(max_q, dim, emb_bits)   # position in the sentence being generated
        self.wq = QLinear(ngram * dim + (dim if mem else 0), dim, emb_bits)        # attention query
        self.fc1 = QLinear((ngram + 4) * dim + (2 * dim if mem else 0), hidden, fc1_bits)
        self.fc2 = QLinear(hidden, dim, emb_bits)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.copy_gain = nn.Parameter(torch.tensor(1.0))
        self.attn_scale = nn.Parameter(torch.tensor(5.0))
        self.drop = nn.Dropout(dropout)

    def forward(self, ctx, stage, win, tgt=None, mem=None, pos=None):
        """Training / evaluation: pass tgt (teacher forcing). Generation: pass mem [B,T,d] and pos [B,T] instead."""
        B, T, _ = win.shape
        L, d = ctx.shape[2], self.dim
        E = self.emb.qweight()                                              # [V,d]
        mask = ctx != PAD                                                   # [B,3,L]
        ce = F.embedding(ctx, E)                                            # [B,3,L,d]
        m = mask.unsqueeze(-1).to(ce.dtype)
        pooled = ((ce * m).sum(2) / m.sum(2).clamp_min(1.0).sqrt()).reshape(B, -1)   # [B,3d]
        g = F.embedding(win, E).reshape(B, T, -1)                           # [B,T,(N-1)d]
        s = F.embedding(stage, self.stage.qweight())                        # [B,d]
        s_exp = s.unsqueeze(1).expand(B, T, d)
        extra = []
        if self.mem:
            if tgt is not None:                       # sum of all EARLIER target words / sqrt(position)
                te = F.embedding(tgt, E) * (tgt != PAD).unsqueeze(-1).to(E.dtype)
                steps = torch.arange(T, device=win.device)
                mem = (torch.cumsum(te, dim=1) - te) / steps.clamp_min(1).to(E.dtype).sqrt().view(1, T, 1)
                pos = steps.view(1, T).expand(B, T)
            extra = [mem, F.embedding(pos, self.pos.qweight())]
        # copy attention over every context word
        qin = torch.cat([g, s_exp] + extra[:1], dim=-1)
        q = self.wq(rms(qin))                                               # [B,T,d]
        keys = (ce + self.seg.qweight().reshape(1, 3, 1, d)).reshape(B, 3 * L, d)
        vals = ce.reshape(B, 3 * L, d)
        scores = torch.bmm(q, keys.transpose(1, 2)) * (self.attn_scale / math.sqrt(d))
        scores = scores.masked_fill(~mask.reshape(B, 1, 3 * L), -1e9)
        a = torch.bmm(torch.softmax(scores, dim=-1), vals)                  # [B,T,d]
        # main network
        x = torch.cat([g, pooled.unsqueeze(1).expand(B, T, 3 * d), s_exp, a] + extra, dim=-1)
        x = self.drop(rms(x))
        h = self.fc2(F.relu(self.fc1(x)))
        h = rms(h + self.copy_gain * rms(a))
        return self.logit_scale * F.linear(h, E)                            # [B,T,V]


# ----------------------------------------------------------------------------- size accounting
def _q_bytes(n, bits):
    return n * bits / 8 + n / GROUP * 2          # packed codes + fp16 scale per group


def size_bytes(V, d, N, H, eb, fb, mem=False, max_q=32):
    total = (_q_bytes(V * d, eb) + _q_bytes(3 * d, eb) + _q_bytes(2 * d, eb)
             + _q_bytes(d * (N * d + (d if mem else 0)), eb)
             + _q_bytes(H * ((N + 4) * d + (2 * d if mem else 0)), fb) + _q_bytes(d * H, eb) + HEADER_BYTES)
    if mem:
        total += _q_bytes(max_q * d, eb)
    return total


def fit_hidden(V, d, N, eb, fb, target_kb, mem=False, max_q=32):
    best = None
    for H in range(GROUP, 16384, GROUP):
        if size_bytes(V, d, N, H, eb, fb, mem, max_q) <= target_kb * 1024:
            best = H
        else:
            break
    if best is None:
        sys.exit(f"Even hidden={GROUP} does not fit in {target_kb} KB with vocab {V}, dim {d}. "
                 f"Lower --dim or --vocab-size, or use --emb-bits 2.")
    return best


def size_report(model):
    rows, total = [], HEADER_BYTES
    for name, mod in model.named_children():
        if hasattr(mod, "bits"):
            n = mod.weight.numel()
            b = _q_bytes(n, mod.bits)
            rows.append((name, tuple(mod.weight.shape), mod.bits, b))
            total += b
    return rows, total


# ----------------------------------------------------------------------------- helpers
def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def check_arch(cfg, path):
    if cfg.get("arch") != ARCH:
        sys.exit(f"{path} was made by the old model (architecture v1) and cannot be loaded. "
                 f"Train a new model with a new --out-dir.")


def make_model(cfg, dropout=0.0):
    return InterviewLM(cfg["vocab_size"], cfg["dim"], cfg["hidden"], cfg["ngram"], dropout,
                       cfg["emb_bits"], cfg["fc1_bits"], cfg.get("mem", False), cfg.get("max_q_len", 32))


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    check_arch(ck["cfg"], path)
    model = make_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def evaluate(model, data, bs=256):
    """-> (overall val loss, [loss on question-1 tokens, loss on question-2 tokens])"""
    model.eval()
    V = model.emb.weight.shape[0]
    tot, cnt = [0.0, 0.0], [0.0, 0.0]
    for i in range(0, data["ctx"].shape[0], bs):
        sl = slice(i, i + bs)
        tgt = data["tgt"][sl]
        logits = model(data["ctx"][sl], data["stage"][sl], data["win"][sl], tgt=tgt)
        loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=PAD,
                               reduction="none").reshape(tgt.shape)
        m = (tgt != PAD).float()
        st = data["stage"][sl]
        for k in (0, 1):
            sel = st == k
            tot[k] += (loss * m)[sel].sum().item()
            cnt[k] += m[sel].sum().item()
    model.train()
    overall = (tot[0] + tot[1]) / max(cnt[0] + cnt[1], 1.0)
    return overall, [tot[k] / cnt[k] if cnt[k] > 0 else float("nan") for k in (0, 1)]


def lr_at(step, base, warmup, max_steps):
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def resolve_device(name):
    """'auto' -> cuda if available else cpu. An unavailable 'cuda' falls back to cpu instead of crashing."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA not available, falling back to CPU.")
        name = "cpu"
    return name


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    device = resolve_device(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.startswith("cuda") else
                                 f" ({torch.get_num_threads()} threads)"))
    os.makedirs(a.out_dir, exist_ok=True)
    best_path = os.path.join(a.out_dir, "best.pt")
    last_path = os.path.join(a.out_dir, "last.pt")

    ck = None
    if a.resume:
        src = last_path if os.path.exists(last_path) else best_path
        if not os.path.exists(src):
            sys.exit(f"--resume given but no checkpoint found in {a.out_dir}")
        ck = torch.load(src, map_location=device, weights_only=False)
        check_arch(ck["cfg"], src)
        print(f"Resuming from {src} (step {ck['step']})")
    elif os.path.exists(last_path) and not a.fresh:
        sys.exit(f"{last_path} already exists. Use --resume to continue, or --fresh to start over "
                 f"(this overwrites the old checkpoints), or pick a new --out-dir.")

    recs = load_records(a.data)
    if ck:
        cfg, vocab = ck["cfg"], ck["vocab"]
    else:
        vocab = build_vocab(recs, a.vocab_size, a.min_count)
        use_mem = not a.no_mem
        hidden = a.hidden or fit_hidden(len(vocab), a.dim, a.ngram, a.emb_bits, a.fc1_bits, a.target_kb,
                                        use_mem, a.max_q_len)
        cfg = dict(arch=ARCH, vocab_size=len(vocab), dim=a.dim, hidden=hidden, ngram=a.ngram,
                   ctx_len=a.ctx_len, max_q_len=a.max_q_len, emb_bits=a.emb_bits, fc1_bits=a.fc1_bits,
                   mem=use_mem)
    w2i = {w: i for i, w in enumerate(vocab)}
    casing = ck.get("casing", {}) if ck else build_casing(recs)

    if a.val_data:                       # explicit held-out file (names/projects never seen in training)
        train_recs, val_recs = recs, load_records(a.val_data)
        print(f"Using {a.val_data} as the held-out validation set ({len(val_recs)} records)")
    else:                                # random split of the single data file
        rng = random.Random(a.seed)
        idx = list(range(len(recs)))
        rng.shuffle(idx)
        n_val = max(1, int(len(recs) * a.val_frac)) if len(recs) > 1 else 0
        val_recs = [recs[i] for i in idx[:n_val]] or recs
        train_recs = [recs[i] for i in idx[n_val:]] or recs

    train = build_sequences(train_recs, w2i, cfg["ctx_len"], cfg["max_q_len"], cfg["ngram"], device)
    val = build_sequences(val_recs, w2i, cfg["ctx_len"], cfg["max_q_len"], cfg["ngram"], device)
    N = train["ctx"].shape[0]
    print(f"Records: {len(train_recs)} train / {len(val_recs)} val | sequences: {N} train / "
          f"{val['ctx'].shape[0]} val | vocab: {len(vocab)}")

    model = make_model(cfg, a.dropout).to(device)
    rows, total = size_report(model)
    for name, shape, bits, b in rows:
        print(f"  {name:6s} {str(shape):14s} {bits}-bit  {b / 1024:7.1f} KB")
    vocab_kb = sum(len(w) + 1 for w in vocab) / 1024
    print(f"Model: dim {cfg['dim']}, hidden {cfg['hidden']}, ngram {cfg['ngram']}, sentence memory "
          f"{'on' if cfg.get('mem') else 'off'}, emb {cfg['emb_bits']}-bit, fc1 {cfg['fc1_bits']}-bit")
    print(f"Packed model size: {total / 1024:.1f} KB (limit {a.max_kb} KB) | vocab text for the ESP32: ~{vocab_kb:.1f} KB extra")
    if total > a.max_kb * 1024:
        sys.exit(f"Model is {total / 1024:.1f} KB, over the {a.max_kb} KB limit. Lower --target-kb / --dim / --hidden.")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    step, best, bad = 0, float("inf"), 0
    if ck:
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step, best, bad = ck["step"], ck.get("best_val", float("inf")), ck.get("bad_evals", 0)

    stop = {"req": False}

    def on_signal(signum, frame):
        if stop["req"]:
            print("\nForced exit.", flush=True)
            os._exit(1)
        stop["req"] = True
        print("\nStop requested: finishing this step, saving, then exiting "
              "(press Ctrl+C again to force quit)...", flush=True)

    signal.signal(signal.SIGINT, on_signal)
    try:
        signal.signal(signal.SIGTERM, on_signal)
    except (ValueError, OSError):
        pass

    def checkpoint(train_loss):
        nonlocal best, bad
        v, per = evaluate(model, val)
        improved = v < best
        if improved:
            best, bad = v, 0
            atomic_save({"model": model.state_dict(), "cfg": cfg, "vocab": vocab,
                         "step": step, "val_loss": v, "casing": casing}, best_path)       # same file, overwritten
        else:
            bad += 1
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg, "vocab": vocab,
                     "step": step, "best_val": best, "bad_evals": bad, "casing": casing}, last_path)
        tl = f"{train_loss:.4f}" if train_loss is not None else "  -   "
        print(f"step {step:6d} | train {tl} | val {v:.4f} (q1 {per[0]:.3f} / q2 {per[1]:.3f}) | "
              f"best {best:.4f}{'  <- saved best.pt' if improved else ''}", flush=True)

    model.train()
    acc, acc_n, last_eval_step, t0 = torch.zeros((), device=device), 0, step, time.time()
    V = len(vocab)
    while step < a.max_steps and not stop["req"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.max_steps)
        b = torch.randint(0, N, (min(a.batch_size, N),), device=device)
        logits = model(train["ctx"][b], train["stage"][b], train["win"][b], tgt=train["tgt"][b])
        loss = F.cross_entropy(logits.reshape(-1, V), train["tgt"][b].reshape(-1), ignore_index=PAD)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        acc += loss.detach()
        acc_n += 1
        if step % a.eval_every == 0:
            checkpoint((acc / acc_n).item())
            acc, acc_n, last_eval_step = torch.zeros((), device=device), 0, step
            if a.patience and bad >= a.patience:
                print(f"No val improvement for {a.patience} checks - stopping early.")
                break

    if last_eval_step != step or not os.path.exists(best_path):
        checkpoint((acc / acc_n).item() if acc_n else None)
    print(f"Done at step {step} ({time.time() - t0:.0f}s). Best val loss {best:.4f} -> {best_path}")
    print(f"Resume later with:  python {os.path.basename(sys.argv[0])} train --data {a.data} "
          f"--out-dir {a.out_dir} --resume")


# ----------------------------------------------------------------------------- generate
@torch.no_grad()
def run_generate(model, vocab, cfg, intro, q1=None, a1=None, temperature=0.0, top_k=5, device="cpu",
                 beam=5, length_penalty=0.6, casing=None):
    """beam > 1: beam search (recommended). beam = 1: greedy, or sampling when temperature > 0.
    A question ends at '?'. Blocks immediate repeats, repeated trigrams and words used too often."""
    w2i = {w: i for i, w in enumerate(vocab)}
    L, N, d = cfg["ctx_len"], cfg["ngram"], cfg["dim"]
    two = bool(q1 and a1)
    ctx = torch.tensor([[enc_ctx(intro, w2i, L),
                         enc_ctx(q1, w2i, L) if two else [PAD] * L,
                         enc_ctx(a1, w2i, L) if two else [PAD] * L]], device=device)
    stage = torch.tensor([1 if two else 0], device=device)
    E = model.emb.qweight()
    q_id = w2i.get("?", -1)
    max_len, min_len = cfg["max_q_len"], 4
    NEG = -float("inf")

    def next_logprobs(out, run, t):
        hist = [BOS] * (N - 1) + out
        win = torch.tensor([[hist[-(N - 1):]]], device=device)
        kw = {}
        if model.mem:
            kw = dict(mem=(run / math.sqrt(max(t, 1))).view(1, 1, d), pos=torch.tensor([[t]], device=device))
        logits = model(ctx, stage, win, **kw)[0, 0].clone()
        logits[[PAD, UNK, BOS]] = NEG
        if len(out) < min_len:
            logits[EOS] = NEG
        if out:
            logits[out[-1]] = NEG                                  # never the same word twice in a row
            for tk in set(out):
                if out.count(tk) >= (2 if len(vocab[tk]) > 3 else 3):
                    logits[tk] = NEG                               # content words at most twice
            if len(out) >= 2:
                for i in range(len(out) - 2):
                    if (out[i], out[i + 1]) == (out[-2], out[-1]):
                        logits[out[i + 2]] = NEG                   # no repeated trigram
        return torch.log_softmax(logits, dim=-1)

    zero = torch.zeros(d, device=device)
    if beam <= 1:
        out, run = [], zero
        for t in range(max_len):
            logits = next_logprobs(out, run, t)
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                vals, ids = torch.topk(logits / temperature, top_k)
                nxt = int(ids[torch.multinomial(F.softmax(vals, -1), 1)])
            if nxt == EOS:
                break
            out.append(nxt)
            run = run + E[nxt]
            if nxt == q_id:
                break
        return detokenize([vocab[i] for i in out], casing)

    live, done = [(0.0, [], zero)], []
    for t in range(max_len):
        cands = []
        for lp, out, run in live:
            logp = next_logprobs(out, run, t)
            vals, ids = torch.topk(logp, beam)
            cands += [(lp + v, out, run, i) for v, i in zip(vals.tolist(), ids.tolist()) if v > NEG]
        cands.sort(key=lambda c: c[0], reverse=True)
        live = []
        for lp, out, run, i in cands:
            if len(live) >= beam:
                break
            if i == EOS:
                done.append((lp, out))
            elif i == q_id:
                done.append((lp, out + [i]))
            else:
                live.append((lp, out + [i], run + E[i]))
        if not live:
            break
    done += [(lp, out) for lp, out, _ in live]
    if not done:
        return ""
    best = max(done, key=lambda h: h[0] / (max(len(h[1]), 1) ** length_penalty))[1]
    return detokenize([vocab[i] for i in best], casing)


def cmd_generate(a):
    dev = resolve_device(a.device)
    model, ck = load_model(a.ckpt, dev)
    vocab, cfg, casing = ck["vocab"], ck["cfg"], ck.get("casing", {})
    kw = dict(temperature=a.temperature, top_k=a.top_k, device=dev, beam=a.beam,
              length_penalty=a.length_penalty, casing=casing)
    if a.examples:                                    # inspect behaviour on real records from a data file
        recs = load_records(a.examples)
        for r in random.Random(0).sample(recs, min(a.n, len(recs))):
            print("INTRO :", r["intro"])
            print("  model q1:", run_generate(model, vocab, cfg, r["intro"], **kw))
            print("  data  q1:", r["q1"])
            if r.get("q2"):
                print("  model q2:", run_generate(model, vocab, cfg, r["intro"], r["q1"], r["a1"], **kw))
                print("  data  q2:", r["q2"])
            print()
        return
    if not a.intro:
        sys.exit("give --intro \"...\" or --examples data/test.jsonl")
    print(run_generate(model, vocab, cfg, a.intro, a.q1, a.a1, **kw))


# ----------------------------------------------------------------------------- export
def cmd_export(a):
    model, ck = load_model(a.ckpt, "cpu")
    cfg, vocab = ck["cfg"], ck["vocab"]
    order = ["emb", "seg", "stage"] + (["pos"] if cfg.get("mem") else []) + ["wq", "fc1", "fc2"]
    with open(a.out, "wb") as f:
        f.write(struct.pack("<4s11H3f", b"ESPQ", 3, len(vocab), cfg["dim"], cfg["hidden"], cfg["ngram"],
                            GROUP, cfg["ctx_len"], cfg["emb_bits"], cfg["fc1_bits"],
                            cfg.get("max_q_len", 32), int(bool(cfg.get("mem"))),
                            float(model.logit_scale), float(model.copy_gain), float(model.attn_scale)))
        for name in order:
            mod = getattr(model, name)
            codes, scales = to_codes(mod.weight, mod.bits)
            f.write(scales.numpy().tobytes())
            f.write(pack_bits(codes, mod.bits).numpy().tobytes())
            print(f"{name:6s} shape {tuple(mod.weight.shape)} {mod.bits}-bit")
    with open(os.path.splitext(a.out)[0] + "_vocab.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(vocab))
    print(f"Wrote {a.out} ({os.path.getsize(a.out) / 1024:.1f} KB) and vocab ({len(vocab)} words)")
    print("Layout: header '<4s11H3f' = magic, version(3), vocab, dim, hidden, ngram, group, ctx_len, emb_bits,\n"
          "        fc1_bits, max_q_len, mem_flag, then floats logit_scale, copy_gain, attn_scale.\n"
          "Then for emb, seg, stage, [pos if mem_flag], wq, fc1, fc2: [fp16 scales, one per 32 weights][packed codes].\n"
          "Sentence memory: keep run = sum of embeddings of the words generated so far; at step t feed run/sqrt(max(t,1))\n"
          "and the pos[t] embedding (both go into the attention query and the fc1 input, after the attended vector).\n"
          "dequant: w = (code - (2^bits - 1)/2) * scale. Matrices are [out][in]; groups run along each row.\n"
          "forward: see InterviewLM.forward (RMS norm eps=1e-6, no biases, tied output = emb).")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out-dir", default="checkpoints_v2")
    t.add_argument("--device", default="auto", help="auto | cpu | cuda")
    t.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    t.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt")
    t.add_argument("--fresh", action="store_true", help="allow overwriting existing checkpoints")
    t.add_argument("--dim", type=int, default=96, help="embedding size (multiple of 32)")
    t.add_argument("--hidden", type=int, default=0, help="hidden size; 0 = largest that fits --target-kb")
    t.add_argument("--emb-bits", type=int, default=4, choices=[2, 4])
    t.add_argument("--fc1-bits", type=int, default=2, choices=[2, 4])
    t.add_argument("--target-kb", type=float, default=198.0, help="auto-size the hidden layer up to this")
    t.add_argument("--max-kb", type=float, default=200.0, help="refuse to train if the model is bigger")
    t.add_argument("--ngram", type=int, default=4, help="N of the n-gram window (uses N-1 previous words)")
    t.add_argument("--no-mem", action="store_true", help="disable the sentence memory (old architecture)")
    t.add_argument("--vocab-size", type=int, default=2048)
    t.add_argument("--min-count", type=int, default=2, help="min count for context-only words")
    t.add_argument("--ctx-len", type=int, default=72, help="max words kept per context segment")
    t.add_argument("--max-q-len", type=int, default=32, help="max tokens in a question (incl. <eos>)")
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--warmup", type=int, default=200)
    t.add_argument("--max-steps", type=int, default=100000)
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--patience", type=int, default=0, help="stop after N evals w/o improvement (0 = off)")
    t.add_argument("--val-data", default=None, help="held-out file (e.g. test.jsonl); overrides --val-frac")
    t.add_argument("--val-frac", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=1337)
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser("generate")
    g.add_argument("--ckpt", default="checkpoints_v2/best.pt")
    g.add_argument("--device", default="auto")
    g.add_argument("--intro")
    g.add_argument("--examples", help="data file (e.g. data/test.jsonl): show model vs data questions")
    g.add_argument("--n", type=int, default=8, help="how many --examples to show")
    g.add_argument("--beam", type=int, default=5, help="beam width; 1 = greedy")
    g.add_argument("--length-penalty", type=float, default=0.6)
    g.add_argument("--q1", help="give q1 AND a1 to ask the second question")
    g.add_argument("--a1")
    g.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    g.add_argument("--top-k", type=int, default=5)
    g.set_defaults(fn=cmd_generate)

    e = sub.add_parser("export")
    e.add_argument("--ckpt", default="checkpoints_v2/best.pt")
    e.add_argument("--out", default="interviewer.bin")
    e.set_defaults(fn=cmd_export)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()