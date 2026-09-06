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
unique_chars = sorted(list(set(''.join(words))))
chars = ['.'] + unique_chars
vocab_size = len(chars)

print(vocab_size)
print(chars)

stoi = {s:i for i,s in enumerate(chars)}

itos = {i:s for s,i in stoi.items()}

## count table

N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    N[ix1, ix2] += 1

P = (N+1).float()
P /= P.sum(1, keepdims = True)

g = torch.Generator().manual_seed(2147483647)

for i in range(5):
  out = []
  ix = 0
  while True:
    p = P[ix]
    ix = torch.multinomial(p, num_samples = 1,  replacement = True, generator = g).item()
    out.append(itos[ix])
    if ix == 0:
      break

  print(''.join(out))

log_likelihood = 0.0
n = 0

for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1, ix2]
    logprob = torch.log(prob)
    log_likelihood += logprob
    n += 1

print(f'{log_likelihood=}')
nll = -log_likelihood
print(f'{nll=}')
print(f'{nll/n}')

## nn

xs, ys = [], []
for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    xs.append(ix1)
    ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()

print('number of examples: ', num)

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((vocab_size, vocab_size), generator = g, requires_grad = True)

for k in range(100):
  xenc = F.one_hot(xs, num_classes = vocab_size).float()
  logits = xenc @ W
  counts = logits.exp()
  probs = counts / counts.sum(1, keepdims = True)
  loss = -probs[torch.arange(num), ys].log().mean()
  print(loss.item())

  W.grad = None
  loss.backward()

  W.data -= 50.0 * W.grad

for _ in range(5):
  out = []
  ix = 0
  while True:
    xenc = F.one_hot(torch.tensor([ix]), num_classes=vocab_size).float()
    logits = xenc @ W
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims=True)
    
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    if ix == 0:
      break
    out.append(itos[ix])
  print(''.join(out))