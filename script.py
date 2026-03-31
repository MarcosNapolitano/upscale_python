import cv2
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=4)

upsampler = RealESRGANer(
    scale=4,
    model_path='./weights/RealESRGAN_x4plus.pth',
    model=model,
    tile=0,       # si te quedás sin VRAM, ponele 400-512
    tile_pad=10,
    pre_pad=0,
    half=True    # True si tenés GPU con soporte fp16
)

img = cv2.imread('test.jpg', cv2.IMREAD_UNCHANGED)
output, _ = upsampler.enhance(img, outscale=4)
cv2.imwrite('output.jpg', output)
