import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset,DataLoader 
from torchsummary import summary 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt 
import pandas as pd 
import numpy as np 
device='cuda' if torch.cuda.is_available() else 'cpu'
data_df=pd.read_csv('/content/rice-type-classification/riceClassification.csv')
data_df.head()
data_df.dropna(inplace=True)
data_df.drop(['id'],axis=1,inplace=True)
original_df=data_df.copy()
for column in data_df.columns:
  data_df[column]=data_df[column]/data_df[column].abs().max()
data_df.head()

x=np.array(data_df.iloc[:,:-1])
y=np.array(data_df.iloc[:,-1])
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3)
x_test,x_val,y_test,y_val=train_test_split(x_test,y_test,test_size=0.5)
class dataset(Dataset):
  def __init__(self,x,y):
    self.x=torch.tensor(x,dtype=torch.float32).to(device)
    self.y=torch.tensor(y,dtype=torch.float32).to(device)
  def __len__(self):
    return len(self.x) 
  def __getitem__(self,index):
    return self.x[index],self.y[index]

training_data=dataset(x_train,y_train)
validation_data=dataset(x_val,y_val)
test_data=dataset(x_test,y_test)

train_dataloader=DataLoader(training_data,batch_size=8,shuffle=True)
test_dataloader=DataLoader(validation_data,batch_size=8,shuffle=True)
val_dataloader=DataLoader(test_data,batch_size=8,shuffle=True)
HIDDEN_NEURONS=10
class MyModel(nn.Module):
  def __init__(self):
    super(MyModel,self).__init__()
    self.input_layer=nn.Linear(x.shape[1],HIDDEN_NEURONS)
    self.linear=nn.Linear(HIDDEN_NEURONS,1)
    self.sigmoid=nn.Sigmoid()

  def forward(self,x):
    x=self.input_layer(x)
    x=self.linear(x)
    x=self.sigmoid(x)
    return x
model=MyModel().to(device)

summary(model,(x.shape[1],))

creterion=nn.BCELoss()
#adaptive moment Estimation
optimizer=Adam(model.parameters(),lr=1e-3)
total_loss_train_plot=[]
total_loss_validation_plot=[]
total_acc_train_plot=[]
total_acc_validation_plot=[]
epochs=10
for epoch in range(epochs):
  total_acc_train=0
  total_acc_validation=0
  total_loss_train=0
  total_loss_validation=0
  for data in train_dataloader:
    inputs,labels=data
    prediction=model(inputs).squeeze(1)

    batch_loss=creterion(prediction,labels)
    total_loss_train+=batch_loss.item()
    acc=((torch.round(prediction)==labels).sum().item())
    total_acc_train+=acc
    batch_loss.backward()
    optimizer.step()
    optimizer.zero_grad()


  with torch.no_grad():
    for data in val_dataloader:
      inputs,labels=data
      prediction=model(inputs).squeeze(1)
      batch_loss=creterion(prediction,labels)
      total_loss_validation+=batch_loss.item()
      acc=((torch.round(prediction)==labels).sum().item())
      total_acc_validation+=acc


  total_loss_train_plot.append(round(total_loss_train/len(train_dataloader),4))
  total_loss_validation_plot.append(round(total_loss_validation/len(val_dataloader),4))
  total_acc_train_plot.append(round(total_acc_train/training_data.__len__()*100,4))
  total_acc_validation_plot.append(round(total_acc_validation/test_data.__len__()*100,4))
  print(f"""Epoch no {epoch+1} Train Loss {total_loss_train/len(train_dataloader)} Train accuracy  {total_acc_train/training_data.__len__()*100}
        Validation Loss {total_loss_validation/len(val_dataloader)}   Validation accuracy {total_acc_validation/test_data.__len__()*100}""")

  print("="*45)