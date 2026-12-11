import torch
from torch import nn
import requests
import zipfile
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
data_path=Path("dataset/")
image_path=data_path
device="cpu"
# import os
# def walk_through_dir(dir_path):
#     for dirpath,dirnames,filenames in os.walk(dir_path):
#         print(print(f"There are {len(dirnames)} directories and {len(filenames)} images in {dirpath}"))
# walk_through_dir(image_path)
train_dir=image_path/"train"
test_dir=image_path/"test"
import random
from PIL import Image
image_path_list=list(image_path.glob("*/*/*.png"))
random_image_path=random.choice(image_path_list)
image_class=random_image_path.parent.stem
img=Image.open(random_image_path)
# print(img.height)
# print(img.width)

data_transform=transforms.Compose([transforms.Grayscale(num_output_channels=1),
                                   transforms.ToTensor()])
train_data=datasets.ImageFolder(root=train_dir,transform=data_transform,target_transform=None)
test_data=datasets.ImageFolder(root=test_dir,transform=data_transform)
class_names=train_data.classes
class_dict=train_data.class_to_idx
BATCH_SIZE=5
train_data_loader=DataLoader(dataset=train_data,
                             batch_size=BATCH_SIZE,
                             num_workers=0,
                             shuffle=True)
test_data_loader=DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             num_workers=0,
                             shuffle=False)
if Path("helper_functions.py").is_file():
  print("exists")
else:
  request=requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/refs/heads/main/helper_functions.py")
  with open("helper_functions.py","wb") as f:
    f.write(request.content)

# img,label=next(iter(train_data_loader))

class AudioClassifierModel(nn.Module):
    def __init__(self,input_shape,hidden_units,output_shape):
     super().__init__()
     self.conv_block_1=nn.Sequential(
        nn.Conv2d(in_channels=input_shape,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2)

      )
     self.conv_block_2=nn.Sequential(
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=hidden_units,
                  out_channels=hidden_units,
                  kernel_size=3,
                  stride=1,
                  padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2)
    )
     self.classifier=nn.Sequential(nn.Flatten(),
                                  nn.Linear(in_features=hidden_units*256,
                                            out_features=output_shape))
    def forward(self,x):
     x=self.conv_block_1(x)
     x=self.conv_block_2(x)
    #  print(x.shape)
     x=self.classifier(x)
    #  print(x.shape)
     return x
    

model_0=AudioClassifierModel(input_shape=1,output_shape=4,hidden_units=15)
random_tensor=torch.randn((1,1,64,64))
model_0(random_tensor)

def print_train_time(start: float,
                     end: float,
                     device: torch.device=None):
  total_time=end-start
  print(f"Train time on {device}: {total_time:.3f} seconds")
  return total_time

def train_step(model,data_loader,loss_fn,optimizer,accuracy_fn,device=device):
  train_loss,train_acc=0,0
  model.train()
  for batch , (X,y) in enumerate (data_loader):
    X,y=X.to(device),y.to(device)
    y_pred=model(X)
    loss=loss_fn(y_pred,y)
    train_loss+=loss
    train_acc+=accuracy_fn(y_true=y,y_pred=y_pred.argmax(dim=1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  train_loss/=len(data_loader)
  train_acc/=len(data_loader)
  print(f"Train loss: {train_loss:.5f} | Train acc: {train_acc:.2f}%")

def test_step(model,data_loader,loss_fn,accuracy_fn,device):
  test_loss,test_acc=0,0
  model.eval()
  with torch.inference_mode():
    for X,y in data_loader:
      X,y= X.to(device),y.to(device)
      test_pred=model(X)
      test_loss+=loss_fn(test_pred,y)
      test_acc+=accuracy_fn(y_true=y,y_pred=test_pred.argmax(dim=1))
    test_loss/=len(data_loader)
    test_acc/=len(data_loader)
    print(f"Test Loss: {test_loss: .5f} | Test acc: {test_acc: .2f}%\n")

from helper_functions import accuracy_fn
loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)
epochs=18


from timeit import default_timer as timer
from tqdm.auto import tqdm
train_time_start_model_0=timer()
for epoch in tqdm(range(epochs)):
  print(f"Epoch:{epoch}\n----")
  train_step(model=model_0,data_loader=train_data_loader,loss_fn=loss_fn,
             optimizer=optimizer,accuracy_fn=accuracy_fn,device=device
             )
  test_step(model=model_0,data_loader=test_data_loader,loss_fn=loss_fn,
            accuracy_fn=accuracy_fn,device=device)
train_time_end_model_0=timer()
total_train_time_model_2=print_train_time(start=train_time_start_model_0,
                                          end=train_time_end_model_0,
                                          device=device)
# Save the model's state dictionary (the learned weights)
torch.save(model_0.state_dict(), "tiny_cnn_weights.pth")
print("Model saved successfully!")

import torch
import matplotlib.pyplot as plt
from mlxtend.plotting import plot_confusion_matrix
from torchmetrics import ConfusionMatrix

print("\n📊 Generating Confusion Matrix...")

# 1. Gather all predictions across the test dataset
test_preds = []
test_truths = []

model_0.eval()
with torch.inference_mode():
    for X, y in test_data_loader:
        X, y = X.to(device), y.to(device)
        
        # Forward pass
        test_logits = model_0(X)
        test_pred_labels = torch.argmax(test_logits, dim=1)
        
        # Store predictions and true labels
        test_preds.append(test_pred_labels.cpu())
        test_truths.append(y.cpu())

# Concatenate batches into single 1D tensors
test_preds_tensor = torch.cat(test_preds)
test_truths_tensor = torch.cat(test_truths)

# 2. Setup the torchmetrics Confusion Matrix
confmat = ConfusionMatrix(task="multiclass", num_classes=len(class_names))
confmat_tensor = confmat(preds=test_preds_tensor, target=test_truths_tensor)

# 3. Plot using mlxtend
fig, ax = plot_confusion_matrix(
    conf_mat=confmat_tensor.numpy(),
    class_names=class_names,
    figsize=(8, 8),
    cmap="Blues",
    show_normed=True # Shows percentages alongside raw counts
)

plt.title("Audio CNN: 4-Class Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.show()