import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
from PIL import Image
from glob import glob
import os
from sklearn.preprocessing import MultiLabelBinarizer

from EDA import EDA


main_df = pd.read_csv('Data_Entry_2017.csv')
eda_df = EDA(main_df.copy())


# In[ ]:


mlb = MultiLabelBinarizer()
df_labels = mlb.fit_transform(
    main_df['Finding Labels'].apply(
        lambda x: [] if x == 'No Finding'
        else x.split('|')
    )
)
print(mlb.classes_)


# In[ ]:


#split - .txt 기준
with open('train_val_list.txt') as f:
    train_val_list = [line.strip() for line in f]
train_df = eda_df[eda_df['Image Index'].isin(train_val_list)]
train_df.head()


# In[ ]:


#pos_weights : 이미지 갯수가 적은 경우 적은 데이터에 가중치 추가
def get_pos_weights(df):
    pos_weights = []
    for i in df.columns:
        labels = np.stack(df[i].values)
        P = labels.sum(axis = 0)
        N = len(labels)
        pos_weights.append((N - P) / P)
    print(pos_weights)
    return pos_weights


# In[ ]:


all_images = glob('**/*.png', recursive=True)
image_dict = {os.path.basename(path): path for path in all_images}
print(len(all_images))


# In[ ]:


train_df = train_df.copy()
train_df['Image Path'] = train_df['Image Index'].map(image_dict)
train_df.columns


# In[ ]:


from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(test_size=0.2, random_state=42)

train_idx, val_idx = next(
    gss.split(train_df, groups=train_df['Patient ID'])
)

train_data = train_df.iloc[train_idx]
val_data = train_df.iloc[val_idx]


# In[ ]:


col = train_data.columns
pos_weights = get_pos_weights(train_data[col[10:len(col)-1]])
train_data[col[10:len(col)-1]]


# In[ ]:


class ChestXrayDataset(Dataset):
    def __init__(self, df, targets, transform=None):
        self.df = df
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['Image Path']
        image = Image.open(img_path).convert('RGB')
        target = torch.tensor(self.targets[idx], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, target


# In[ ]:


train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p = 0.4),
    transforms.RandomVerticalFlip(p=0.4),
    transforms.RandomRotation(40),
    transforms.RandomAffine(
        degrees=0,
        shear=0.2,
        translate=(0.4, 0.4)
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# In[ ]:


train_dataset = ChestXrayDataset(
    train_data, 
    train_data[mlb.classes_].values,
    transform=train_transforms
)
val_dataset = ChestXrayDataset(
    val_data,
    val_data[mlb.classes_].values,
    transform=val_transforms
)


# In[ ]:


train_loader = DataLoader(
    train_dataset,
    batch_size=32, 
    shuffle=True,
    num_workers=4,
    pin_memory=True    
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=True    
)


# In[ ]:


image, target = next(iter(train_loader))
print(image.shape)  # [batch_size, 3, 224, 224]
print(target.shape) # [batch_size, num_classes]


# In[ ]:


# DenseNet121
model = models.densenet121(pretrained=True)
model.classifier = nn.Linear(model.classifier.in_features, len(mlb.classes_))
model = model.to('cuda')


# In[ ]:


criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weights).to('cuda'))# 모델 불균형으로 인한 가중치 추가
optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4
        )
#schduler = torch.optim.lr_scheduler.LambdaLR(optimizer= optimizer, lr_lambda=lambda epoch : 0.95**epoch, last_epoch= -1)


# In[ ]:


class EarlyStopping:
    def __init__(self, patience=3, delta=0.0, path='best_model.pt', verbose=True):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_loss = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss  # loss는 낮을수록 좋으니까 음수로 바꿔서 비교

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)

        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss improved ({self.best_loss:.6f} -> {val_loss:.6f}). Saving model...")
        torch.save(model.state_dict(), self.path)
        self.best_loss = val_loss


# In[ ]:


def val_loss(model, val_loader, criterion):
    all_targets = []
    all_probs = []
    val_loss = 0.0
    with torch.no_grad():
        model.eval()
        for images, targets in val_loader:
            images, targets = images.to('cuda'), targets.to('cuda')#gpu이동

            outputs = model(images)#출력값
            loss = criterion(outputs, targets)
            probs = torch.sigmoid(outputs) # 시그모이드로 확률값으로 변환

            all_targets.extend(targets.cpu().numpy())#입력 차원이 n차원이면 자동으로 변경
            all_probs.extend(probs.cpu().numpy())
            val_loss+= loss.item()
        val_loss = val_loss/len(val_loader)
    all_targets = np.vstack(all_targets)#입력 차원이 n차원이면 자동으로 변경    실제 답
    all_probs = np.vstack(all_probs)#입력 차원이 n차원이면 자동으로 변경        예측값
    return val_loss, all_targets, all_probs


# In[ ]:


early = EarlyStopping(
    patience=4,
    delta = 0.0,
    path = 'best_model.pt',
    verbose=True
)
for epoch in range(30):
    model.train()
    total_loss = 0
    for images1, targets in train_loader:
        images1 = images1.to('cuda')
        targets = targets.to('cuda')

        logit = model(images1)
        loss = criterion(logit, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    dev_loss,_,_ = val_loss(model, val_loader, criterion)

    early(dev_loss, model)
    avg_loss = total_loss / len(train_loader)
    print(f'Epoch {epoch+1}, Loss: {avg_loss:.4f}, devloss: {dev_loss:.4f}')
    if early.early_stop:
        break
#epoch 11이 top


# Accuracy : 정답을 맞춘 비율
# 
# PPV : positive 일때 실제 positive 비율
# 
# Sensitivity : 실제 pos 중 모델이 pos로 예측 비율
# 
# F1 : sen + ppv
# 
# roc_auc : x축 정상인을 환자로 예측, y축 실제 환자 예측 
#     
#     의료사용 이유:  1. 정상 비중이 많아서
#                    
#                    2. 환자에게 정상보다 높은 점수를 줘야함
#                    
#                    3. 민감도가 매우 중요함

# In[ ]:


model.load_state_dict(torch.load('best_model.pt'))


# In[ ]:


model.load_state_dict(torch.load('densenet121_chestxray.pth'))


# In[ ]:


model = model.to('cuda')
model.eval()


# In[ ]:


_, all_targets, all_probs = val_loss(model, val_loader, criterion)


# In[ ]:


from sklearn.metrics import roc_auc_score
auc_scores = []
for i in range(all_targets.shape[1]):# 클래스 데이터
    if len(np.unique(all_targets[:, i])) > 1:  # 클래스에 양성과 음성 샘플이 모두 있는 경우에만 AUC 계산
        auc = roc_auc_score(all_targets[:, i], all_probs[:, i])
    else:# 모두 양성이거나 모두 음성일경우 제외
        auc = np.nan
    auc_scores.append(auc)
for cls, score in zip(mlb.classes_, auc_scores):
    print(f'{cls}: AUC = {score:.4f}')
print(f'Mean AUC: {np.nanmean(auc_scores):.4f}')# 메크로 확률 - 질병별 AUC 평균
micro_auc = roc_auc_score(all_targets, all_probs, average='micro')
print(f'Micro AUC: {micro_auc:.4f}')# 마이크로 확률 - 전체 샘플 기준 AUC


# In[ ]:


worst_auc = np.nanargmin(auc_scores)#nanmax : 값, nanargmax : 인덱스
best_auc = np.nanargmax(auc_scores)
print(f'Worst AUC: {mlb.classes_[worst_auc]} = {auc_scores[worst_auc]:.4f}')
print(f'Best AUC: {mlb.classes_[best_auc]} = {auc_scores[best_auc]:.4f}')
#infiltration 을 높이기


# In[ ]:


from sklearn.metrics import roc_curve
f, axes = plt.subplots(4, 4, figsize=(20, 20))
f.set_size_inches(20, 20)
for i, ax in enumerate(axes.flatten()):# i는 클래스 데이터, ax는 그래프
    if i < len(mlb.classes_):
        cls = mlb.classes_[i]
        fpr, tpr, _ = roc_curve(all_targets[:, i], all_probs[:, i])
        ax.plot(fpr, tpr, label=f'AUC = {auc_scores[i]:.4f}')
        ax.set_title(f'{cls} (AUC: {auc_scores[i]:.4f})')
        ax.set_xlabel('True Label')
        ax.set_ylabel('Predicted Probability')
    else:
        ax.axis('off')
plt.tight_layout()
plt.show()


# In[ ]:


#Best threshold // ROC기준 최적값
thresholds = []
for i in range(all_targets.shape[1]):
    fpr, tpr, thresh = roc_curve(all_targets[:, i], all_probs[:, i])
    optimal_idx = np.argmax(tpr - fpr) #양성이 희귀한 상황이라 적용에 적합하지 않음
    ROC_threshold = thresh[optimal_idx]
    thresholds.append(ROC_threshold)
    print(f'{mlb.classes_[i]}: Optimal Threshold = {ROC_threshold:.4f}')


# In[ ]:


#F1기준 임계값, FP, FN을 고려
from sklearn.metrics import f1_score
thresholds_f1 = []
for i in range(all_targets.shape[1]):
    y_true = all_targets[:, i]
    y_prob = all_probs[:, i]

    ts = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in ts]
    best_t = ts[int(np.argmax(f1s))]
    thresholds_f1.append(best_t)
    print(f"{mlb.classes_[i]}: best-F1 threshold = {best_t:.2f}, F1={max(f1s):.4f}")


# In[ ]:


# 모델 val 데이터 평가 // optimal threshold 적용
all_targets = []
all_preds = []
with torch.no_grad():
    for images, targets in val_loader:
        images, targets = images.to('cuda'), targets.to('cuda')#gpu이동

        outputs = model(images)#출력값
        preds = torch.sigmoid(outputs) # 시그모이드로 확률값으로 변환
        thresholds_tensor = torch.tensor(thresholds).to('cuda')
        preds_bin = (preds >= ROC_threshold).float()# optimal threshold 적용

        all_targets.extend(targets.cpu().numpy())#입력 차원이 n차원이면 자동으로 변경
        all_preds.extend(preds_bin.cpu().numpy())
all_targets = np.vstack(all_targets)#입력 차원이 n차원이면 자동으로 변경
all_preds = np.vstack(all_preds)#입력 차원이 n차원이면 자동으로 변경 


# In[ ]:


from sklearn.metrics import f1_score
f1_scores = []
for i in range(all_targets.shape[1]):
    score = f1_score(all_targets[:, i], all_preds[:, i], zero_division=0)
    f1_scores.append(score)
    print(f'{mlb.classes_[i]}: F1 Score = {score:.4f}')



# In[ ]:


#grad_cam / batch_size = 32라서 한번에 처리하다 보니 cam이 섞여서 해당문제 발생
import torch.nn.functional as F
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hook = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out # layer을 통과한 결과를 사용
        out.register_hook(self._save_grad)  # tensor-level hook (DenseNet에서 안정적)
        #layer에 훅을 거는것이 아닌 tensor에 forward훅을 건다.

    def _save_grad(self, grad):
        self.gradients = grad

    def remove_hooks(self):
        self.hook.remove()

    def generate(self, x, class_idx):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[:, class_idx].sum().backward()

        w = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (w * self.activations).sum(dim=1)
        cam = torch.relu(cam)[0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# In[ ]:


import cv2

mages, labels = next(iter(val_loader))
input_img = images[0:1].to("cuda")   # batch size = 1
target_layer = model.features.denseblock4    # 또는 model.features.norm5
gradcam = GradCAM(model, target_layer)
cam = gradcam.generate(input_img, class_idx=0)

heatmap = cv2.resize(cam, (224, 224))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)  # [:,:,0] 제거

orig = images[0].permute(1,2,0).cpu().numpy()
orig = (orig - orig.min()) / (orig.max() - orig.min() + 1e-8)
orig = np.uint8(255 * orig)

overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)
plt.imshow(overlay); plt.axis("off")


# In[ ]:


#delete hook 
gradcam.remove_hooks()


# In[ ]:


target_layer = model.features.denseblock4
print("forward hooks:", len(target_layer._forward_hooks))
print("backward hooks:", len(target_layer._backward_hooks))


# In[ ]:


for m in model.modules():
    m._forward_hooks.clear()


# In[ ]:



