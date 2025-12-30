# 在import部分添加以下模块
from torch.nn import MSELoss
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import time
import math, time
from sklearn.metrics import mean_squared_error,r2_score
import plotly.express as px
import plotly.graph_objects as go
from utils import split_data
import argparse
import os
from model1 import *
from model import *
from utils import *
from pathlib import Path
parser = argparse.ArgumentParser()
import re
from model3 import *
from model2 import *

# 新增物理约束损失类（插入在模型定义之后，训练循环之前）
class PhysicsConstrainedLoss(nn.Module):
    def __init__(self, lambda_betz=0.1, lambda_eng=0.5):
        super().__init__()
        self.mse = MSELoss()
        self.lambda_betz = lambda_betz
        self.lambda_eng = lambda_eng
        self.rho = 1.225
        self.blade_radius = 40.0  # 假设风机叶片半径40米
        self.eng_limit = 200.0

    def forward(self, pred, target, wind_speed):
        # 计算Betz极限
        A = torch.pi * (self.blade_radius  ** 2)
        betz_limit = 0.593 * 0.5 * self.rho * A * (wind_speed  ** 3)

        # 动态选择约束
        dynamic_limit = torch.where(betz_limit <= self.eng_limit, betz_limit, self.eng_limit)

        # 约束损失
        constraint_loss = torch.mean(torch.relu(pred - dynamic_limit))

        # 总损失
        total_loss = self.mse(pred, target) + \
                     (self.lambda_betz + self.lambda_eng) * constraint_loss
        return total_loss