import sklearn
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.linear_model import SGDClassifier

# 1. 데이터 불러오기
(train_data,train_label),(test_data,test_label) = \
keras.datasets.fashion_mnist.load_data()

# 로지스틱 회귀모델 - 머신러닝
# 딥러닝 - 사진,음성,영상 비정형화된 데이터 > 데이터 분석하는 용도로 사용

print(train_data.shape)
print(test_data.shape)

# 이미지 출력
fig,axs = plt.subplots(1,10,figsize=(10,10))       #fig는 전체그림, axs는 각 이미지가 들어갈 칸
for i in range(10):
    axs[i].imshow(train_data[i],cmap='gray_r')     #cmap='gray_r':회색조로 표시하되 밝고 어두운 색을 반전으로 보여줌
    axs[i].axis('off')                             #축과 눈금 숨겨 이미지만 보이게 함
plt.show()

# 결과값
for i in range(10):
    print(train_label[i],end=' ')

# 2.정규화 작업
# 로지스틱 회귀 - 정규화작업
# 0-255 색상으로 되어 있음.
train_scaled = train_data / 255         #0과 1사이

# 3. 2차원형태를 1차원형태로 변경
# 48000장 28픽셀 x 28픽셀 : 2차원 형태
# 48000wkd 784픽셀 : 1차원형태로 변경
train_scaled = train_scaled.reshape(-1,784)      #펼치기, -1: 개수는 알아서 계산하라는 뜻
print('-'*45)
print(train_scaled.shape)


#4. 데이터 분리
#훈련데이터,테스트데이터 분리
train_scaled,val_scaled,train_label,val_label = \
train_test_split(train_scaled,train_label,test_size=0.2,random_state=42)


#--------------------------------------------------------------------------
# 5. 딥러닝 dense층 구성
# 결과 0-9 총 10개
# keras 기본층 : Dense
dense = keras.layers.Dense(10,activation='softmax',input_shape=(784,))       #softmax:확률

# 6. 모델생성
model = keras.Sequential([dense])

# 0,1,2,3...9 -> 원핫인코딩 형태로 되어야 함.
# 0000000000,0000000010,0000000100,0000001000
model.compile(loss='sparse_categorical_crossentropy',metrics=['accuracy'])  #accuracy정확도
print(train_label[:10]) 


# 7. 모델 훈련(학습)
model.fit(train_scaled, train_label, epochs=5)     #에포크: 반복

# 8. 검증
loss,accuracy = model.evaluate(val_scaled,val_label)
print('정확도 : ',accuracy)
print('손실률 : ',loss)