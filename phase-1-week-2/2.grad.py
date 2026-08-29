from graphviz import Digraph

class Value:
  def __init__(self, data, _children = (), _op = '', label = ''):
    self.data = data
    self.grad = 0.0
    self._prev = set(_children)
    self._op = _op
    self.label = label

  def __repr__(self):
    return f"Value(data={self.data})"

  def __add__(self, other):
    out = Value(self.data + other.data, (self, other), '+')
    return out

  def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), '*')
    return out

def trace(root):
  nodes, edges = set(), set()

  def build(v):
    if v not in nodes:
      nodes.add(v)
      for child in v._prev:
        edges.add((child, v))
        build(child)
  build(root)
  return nodes, edges

def draw_dot(root):
  dot = Digraph(format = 'svg', graph_attr={'rankdir': 'LR'})

  nodes, edges = trace(root)
  for n in nodes:
    uid = str(id(n))

    dot.node(name = uid, label = "{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape = 'record')

    if n._op:
      dot.node(name = uid + n._op, label = n._op)
      dot.edge(uid + n._op, uid)
  
  for n1, n2 in edges:
    dot.edge(str(id(n1)), str(id(n2)) + n2._op)

  return dot

def lol():
  h = 0.001

  a = Value(2.0, label = 'a')
  b = Value(-3.0, label = 'b')
  c = Value(10.0, label = 'c')

  e = a * b
  e.label = 'e'

  d = e + c
  d.label = 'd'

  f = Value(-2.0, label = 'f')

  L = d * f
  L.label = 'L'

  L1 = L.data

  a = Value(2.0, label = 'a')
  b = Value(-3.0, label = 'b')
  c = Value(10.0, label = 'c')

  e = a * b
  e.label = 'e'

  d = e + c
  d.label = 'd'

  f = Value(-2.0, label = 'f')

  L = d * f
  L.label = 'L'

  L2 = L.data

  print((L2 - L1) / h)

  L.grad = 1.0

  d.grad = -2.0 # dL/dd -> f -> L = d*f
  f.grad = 4.0 # dL/df -> d -> L = d*f

  '''
  d = e + c
  dd / dc = 1.0
  dd / de = 1.0

  dL / dc = (dL / dd) * (dd / dc)
  (dL / dd) -> -2.0
  (dd / dc) -> 1.0
  dL / dc = -2.0

  dL / de = (dL / dd) * (dd / de)
  (dL / dd) -> -2.0
  (dd / de) -> 1.0
  dL / de = -2.0
  '''
  c.grad = -2.0
  e.grad = -2.0

  '''
  dL / da = (dL / de) * (de / da)

  (dL / de) -> -2.0
  e = a * b
  de / da -> b

  dL / db = (dL / de) * (de / db)
  (dL / de) -> -2.0
  de / db -> a
  '''
  a.grad = -2.0 * -3.0
  b.grad = -2.0 * 2.0

  a.data += 0.01 * a.grad
  b.data += 0.01 * b.grad
  c.data += 0.01 * c.grad
  d.data += 0.01 * d.grad

  e = a * b
  d = e + c
  L = d * f

  print(L.data)

  return L

L = lol()

dot = draw_dot(L)
with open("2.grad.svg", "w", encoding="utf-8") as f:
  f.write(dot.pipe().decode('utf-8'))