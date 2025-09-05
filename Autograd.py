import torch
import matplotlib.pyplot as plt

import math
a=torch.linspace(0.,2.*math.pi,steps=25,requires_grad=True)
b=torch.sin(a)
plt.plot(b.detach())
c=2*b
d=c+1
out=d.sum()
print(d)
print(out)
print('d')
print(d.grad_fn)
print(d.grad_fn.next_functions)
print(d.grad_fn.next_functions[0][0].next_functions)
print(d.grad_fn.next_functions[0][0].next_functions[0][0].next_functions)

out.backward()
print(a.grad)
plt.plot(a.detach(),a.grad.detach())

# *Autograd in Training*

BATCH_SIZE=16
DIM_IN=1000
hidden_size=100
DIM_OUT=10
class TinyModel(torch.nn.Module):
  def __init__(self):
    super(TinyModel,self).__init__()
    self.layer1=torch.nn.Linear(1000,100)
    self.relu=torch.nn.ReLU()
    self.layer2=torch.nn.Linear(100,10)
  def forward(self,x):
    x=self.layer1(x)
    x=self.relu(x)
    x=self.layer2(x)
    return x
some_input=torch.randn(BATCH_SIZE,DIM_IN,requires_grad=False)
ideal_output=torch.randn(BATCH_SIZE,DIM_OUT,requires_grad=False)
model=TinyModel()

optimizer=torch.optim.SGD(model.parameters(),lr=0.001)
prediction=model(some_input)

loss=(ideal_output-prediction).pow(2).sum()
print(loss)


print(model.layer2.weight[0][0:10])
print(model.layer2.weight.grad)

loss.backward()
print(model.layer2.weight[0][0:10])
print(model.layer2.weight.grad[0][0:10])

optimizer.step()
print(model.layer2.weight[0][0:10])
print(model.layer2.weight.grad[0][0:10])

print(model.layer2.weight.grad[0][0:10])
for _ in range(5):
  prediction=model(some_input)

  loss=(ideal_output-prediction).pow(2).sum()
  loss.backward()
print(model.layer2.weight.grad[0][0:10])
print("="*25)


optimizer.zero_grad()
print(model.layer2.weight.grad[0][0:10])


# Turning Autograd off and on


a=torch.ones(2,3,requires_grad=True)
print(a)
b=2*a
print(b)


with torch.no_grad():
  c2=a+b
print(c2)
print(a)

x=torch.rand(5,requires_grad=True)
y=x.detach()
print(x)
print(y)

# Autograd inplace operation

a=torch.linspace(0.,2. *math.pi,steps=25,requires_grad=True)
a+=1

import torch

x = torch.tensor([5.0, 3.0], requires_grad=True)

# Scalar output (just one number)
y = (x**2)# y = 2^2 + 3^2 = 13

y.backward()       # ✅ works (no need to pass anything)

print("x.grad =", x.grad)


