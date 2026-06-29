import cv2
import pytesseract

# 读取图片
image_path = '/home/duanlei/AccPriSTI/Trash_test/image.png'  # 请根据实际路径调整
image = cv2.imread(image_path)

# 使用Tesseract OCR提取文字
text = pytesseract.image_to_string(image)

# 按行分割并输出提取的文字内容
lines = text.splitlines()
for line in lines:
    print(line)
