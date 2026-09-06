import json
import torch
import torch.nn.functional as F

def tr_lower(word):
  translation = str.maketrans({
    "I": "ı",
    "İ": "i",
    "Â": "a",
    "â": "a",
    "Î": "i",
    "î": "i",
    "Û": "u",
    "û": "u",
    "š": "s",
    "Š": "s",
  })
  return word.translate(translation).lower()

with open('turkce-isimler.json', 'r', encoding='utf-8') as f:
  data = json.load(f)

words = [tr_lower(person['name']) for person in data]

x1 = int(0.8 * len(words))
x2 = int(0.9 * len(words))
tr_words = words[:x1]
val_words = words[x1:x2]
test_words = words[x2:]

unique_chars = sorted(list(set(''.join(words))))
chars = ['.'] + unique_chars
vocab_size = len(chars)

print(vocab_size)
print(chars)

stoi = {s:i for i,s in enumerate(chars)}
itos = {i:s for s,i in stoi.items()}

## count table

print("\n\n\n\ncount table\n")

N = torch.zeros((vocab_size, vocab_size, vocab_size), dtype=torch.int32)

for w in tr_words:
  chs = ['.', '.'] + list(w) + ['.']
  for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    ix3 = stoi[ch3]
    N[ix1, ix2, ix3] += 1

smoothings = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
best_smooth = None
best_loss = float('inf')

def trigram_loss(split_words, smoothing):
  P_candidate = (N + smoothing).float()
  P_candidate /= P_candidate.sum(2, keepdims=True)
  
  log_lik = 0.0
  count = 0
  for w in split_words:
    chs = ['.', '.'] + list(w) + ['.']
    for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
      ix1 = stoi[ch1]
      ix2 = stoi[ch2]
      ix3 = stoi[ch3]
      log_lik += torch.log(P_candidate[ix1, ix2, ix3])
      count += 1
  return (-log_lik / count).item()

for s in smoothings:
  dev_loss = trigram_loss(val_words, smoothing=s)
  if dev_loss < best_loss:
    best_loss = dev_loss
    best_smooth = s

print(f"best smoothing: {best_smooth} best loss: {best_loss:.4f}")

trigram_test_loss = trigram_loss(test_words, smoothing=best_smooth)
print(f"trigram count table test loss: {trigram_test_loss:.4f}")

P = (N + best_smooth).float()
P /= P.sum(2, keepdims=True)

g = torch.Generator().manual_seed(2147483647)

for i in range(5):
  out = []
  ix1, ix2 = stoi['.'], stoi['.']
  while True:
    p = P[ix1, ix2]
    ix3 = torch.multinomial(p, num_samples = 1,  replacement = True, generator = g).item()
    if ix3 == 0:
      break
    out.append(itos[ix3])
    ix1, ix2 = ix2, ix3

  print(''.join(out))


## nn

print("\n\n\n\nnn\n")

xs1, xs2, ys_tri = [], [], []
for w in tr_words:
  chs = ['.', '.'] + list(w) + ['.']
  for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
    xs1.append(stoi[ch1])
    xs2.append(stoi[ch2])
    ys_tri.append(stoi[ch3])

xs1 = torch.tensor(xs1)
xs2 = torch.tensor(xs2)
ys_tri = torch.tensor(ys_tri)
num_tri = xs1.nelement()

x1_enc = F.one_hot(xs1, num_classes=vocab_size).float()
x2_enc = F.one_hot(xs2, num_classes=vocab_size).float()
xenc_tri = torch.cat([x1_enc, x2_enc], dim=1)

W_tri = torch.randn((2 * vocab_size, vocab_size), generator=g, requires_grad=True)

for k in range(100):
  logits = xenc_tri @ W_tri
  counts = logits.exp()
  probs = counts / counts.sum(1, keepdims=True)
  loss = -probs[torch.arange(num_tri), ys_tri].log().mean()

  W_tri.grad = None
  loss.backward()
  W_tri.data -= 50.0 * W_tri.grad

print(f"trigram train loss: {loss.item():.4f}")

val_xs1, val_xs2, val_ys = [], [], []
for w in val_words:
  chs = ['.', '.'] + list(w) + ['.']
  for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
    val_xs1.append(stoi[ch1])
    val_xs2.append(stoi[ch2])
    val_ys.append(stoi[ch3])

val_x1_enc = F.one_hot(torch.tensor(val_xs1), num_classes=vocab_size).float()
val_x2_enc = F.one_hot(torch.tensor(val_xs2), num_classes=vocab_size).float()
val_xenc = torch.cat([val_x1_enc, val_x2_enc], dim=1)

val_logits = val_xenc @ W_tri
val_counts = val_logits.exp()
val_probs = val_counts / val_counts.sum(1, keepdims=True)
val_loss = -val_probs[torch.arange(len(val_ys)), torch.tensor(val_ys)].log().mean()
print(f"trigram val loss: {val_loss.item():.4f}")

te_xs1, te_xs2, te_ys = [], [], []
for w in test_words:
  chs = ['.', '.'] + list(w) + ['.']
  for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
    te_xs1.append(stoi[ch1])
    te_xs2.append(stoi[ch2])
    te_ys.append(stoi[ch3])

te_x1_enc = F.one_hot(torch.tensor(te_xs1), num_classes=vocab_size).float()
te_x2_enc = F.one_hot(torch.tensor(te_xs2), num_classes=vocab_size).float()
te_xenc = torch.cat([te_x1_enc, te_x2_enc], dim=1)

te_logits = te_xenc @ W_tri
te_counts = te_logits.exp()
te_probs = te_counts / te_counts.sum(1, keepdims=True)
te_loss = -te_probs[torch.arange(len(te_ys)), torch.tensor(te_ys)].log().mean()
print(f"trigram test loss: {te_loss.item():.4f}")

for _ in range(5):
  out = []
  ix1, ix2 = stoi['.'], stoi['.']
  while True:
    x1_sample = F.one_hot(torch.tensor([ix1]), num_classes=vocab_size).float()
    x2_sample = F.one_hot(torch.tensor([ix2]), num_classes=vocab_size).float()
    x_sample = torch.cat([x1_sample, x2_sample], dim=1)

    logits = x_sample @ W_tri
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims=True)

    ix3 = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    if ix3 == 0:
      break
    out.append(itos[ix3])
    ix1, ix2 = ix2, ix3
  print(''.join(out))