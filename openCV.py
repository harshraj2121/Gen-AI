# import cv2
# import numpy as np
from PIL import Image
import pillow_heif
import cv2
import numpy as np

pillow_heif.register_heif_opener()
img_path = "receipt3.jpg"

pill_image = Image.open(img_path)
format_img = np.array(pill_image)

# gray = cv2.cvtColor(format_img, cv2.COLOR_BGR2GRAY)

# print(gray.shape)
# cv2.imshow("My Display Window", gray)
# cv2.waitKey(0)
# cv2.destroyAllWindows()




# image = cv2.imread("receipt.jpg")









gray = cv2.cvtColor(format_img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

coords = np.column_stack(np.where(thresh > 0))

angle = cv2.minAreaRect(coords)[-1]

if angle < -45:
    angle = 90 + angle


(h,w) = format_img.shape[:2]

center = (w//2,h//2)

matrix = cv2.getRotationMatrix2D(
    center,
    -angle,
    1.0
)


deskew = cv2.warpAffine(
    format_img,
    matrix,
    (w,h),
    flags=cv2.INTER_CUBIC,
    borderMode=cv2.BORDER_REPLICATE
)

cv2.imshow("original Image", format_img)
cv2.imshow("fixed image", deskew)
cv2.waitKey(0)
cv2.destroyAllWindows()