import sys
import numpy
import pandas
import cv2
import matplotlib
import sklearn
print(sys.version)
assert sys.version_info[:2] == (3, 13), "Python 3.13을 선택하세요."
for module in [numpy, pandas, cv2, matplotlib, sklearn]:
    print(module.__name__, module.__version__)
