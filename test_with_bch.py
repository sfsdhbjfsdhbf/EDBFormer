import torch
import torch.nn
import argparse
import os
import numpy as np
from options import HiDDenConfiguration 
import lpips
import utils as u
from model.hidden import *
from noise_layers.noiser import Noiser
from PIL import Image, ImageOps
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import torchvision.utils
import bchlib



if torch.cuda().is_available():
    device = torch.device('cuda') 
else:
    device = torch.device('cpu')

options_file = '/media/whhh/My Passport/workplaceOfZZW/HiDDeN/runs/ytd_dwt_wrapstn_A2B2C2D1E2F1G1_mesg-1-1_img128_m50_strongstn 2022.07.31--17-38-41/options-and-config.pickle'    
checkpoint_file = '/media/whhh/My Passport/workplaceOfZZW/HiDDeN/runs/ytd_dwt_wrapstn_A2B2C2D1E2F1G1_mesg-1-1_img128_m50_strongstn 2022.07.31--17-38-41/checkpoints/ytd_dwt_wrapstn_A2B2C2D1E2F1G1_mesg-1-1_img128_m50_strongstn--epoch-358.pyt'

train_options, hidden_config, noise_config = u.load_options(options_file)
noiser = Noiser(noise_config, device)

checkpoint = torch.load(checkpoint_file)
hidden_net = Hidden(hidden_config, device, noiser, None)
u.model_from_checkpoint(hidden_net, checkpoint)

bch = bchlib.BCH(137, 3)


def save_images_nolyone(original_images, save_path, resize_to=None):
    images = original_images[:original_images.shape[0], :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)

    stacked_images = torch.cat([images], dim=0)
    filename = save_path
    torchvision.utils.save_image(stacked_images, filename, original_images.shape[0], normalize=False)


def encodeImg(img_path, mesg, img_save_path):
    
    if len(mesg) > 3:
        mesg = mesg[0:3]
    data = bytearray(mesg + ' '*(3-len(mesg)), 'utf-8')
    ecc = bch.encode(data)
    packet = data + ecc
    packet_binary = ''.join(format(x, '08b') for x in packet)
    secret = [int(x) for x in packet_binary]
    secret.extend([0,0])
    secret = np.expand_dims(secret, 0)
    message = torch.Tensor(secret).cuda()
    print(message)
    
    name = os.path.basename(img_path).split('.')[0]
    pathh = os.path.dirname(img_path)
    image_pil = Image.open(img_path)
    image = ImageOps.fit(image_pil, (128,128))
    image_tensor = TF.to_tensor(image).cuda()
    image_tensor = image_tensor * 2 - 1  
    image_tensor.unsqueeze_(0)

    encoded_images, middle_images, (y_dct, y_dct_cnn) = hidden_net.encode_on_images([image_tensor, message])
    save_images_nolyone(encoded_images, save_path=img_save_path)
    print("encodeImg done")

def decodeImg(img_path):

    image_pil = Image.open(img_path)
    image = ImageOps.fit(image_pil, (128,128))
    image_tensor = TF.to_tensor(image).cuda()

    # transform from [0, 1] to [-1, 1]
    image_tensor = image_tensor * 2 - 1  
    image_tensor.unsqueeze_(0)

    decoded_messages, _ = hidden_net.decode_on_images(image_tensor)
    decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
    print(decoded_rounded)

    packet_binary = "".join([str(int(bit)) for bit in decoded_rounded[0][:48]])
    packet = bytes(int(packet_binary[i : i + 8], 2) for i in range(0, len(packet_binary), 8))
    packet = bytearray(packet)
    data, ecc = packet[:-bch.ecc_bytes], packet[-bch.ecc_bytes:]

    bitflips = bch.decode_inplace(data, ecc)
    print("bitflips", bitflips)

    if bitflips != -1:
        try:
            code = data.decode("utf-8")
            print("decodeImg done")
            print(code)
            return code
        except:
            print('Failed to decode')
            return None


from flask import Flask, jsonify, request
import uuid
from PIL import Image

app = Flask(__name__,
    static_folder="see/webtest", 
    static_url_path="/static")

@app.route('/')
def hello_world():
    return "Hello World!"


@app.route('/upload', methods=['POST','GET'])
def uploadimg():
    print("jinru")
    temp_url = request.form.get('temp_url')
    img_type = temp_url.split('.')[-1]

    # mesg = request.form.get('mesg')
    print(temp_url)

    f = request.files['file']
    temp_name = str(uuid.uuid1()) + '.' + img_type
    f.save("see/webtest/" + temp_name)


    data = {
        "url":"http://172.25.99.218:6006/static/" + temp_name,        
        "name":"zzw",        
        "age":20    
    }    
    return jsonify(data)

@app.route('/upload2', methods=['POST','GET'])
def uploadimg2():
    print("jinru2")
    temp_url = request.form.get('temp_url')
    img_type = temp_url.split('.')[-1]
    print(temp_url)

    img_width = int(request.form.get('img_width'))
    img_width_rpx = int(request.form.get('img_width_rpx'))
    width = int(img_width * (img_width_rpx / 750))
    print(img_width, img_width_rpx, width)

    f = request.files['file']
    temp_name = str(uuid.uuid1()) + '.' + img_type
    f.save("see/webtest/" + temp_name)

    img1 = Image.open("see/webtest/" + temp_name)
    img1_width = img1.width
    img1_height = img1.height
    left = int((img1_width-width)/2.)
    right = left+width
    upper = int((img1_height-width)/2.)-5
    lower = upper+width
    box = (left, upper, right, lower)
    roi = img1.crop(box)
    # 保存截取的图片
    temp_name1 = str(uuid.uuid1()) + '.' + img_type
    roi.save("see/webtest/" + temp_name1)


    data = {
        "url":"http://172.25.99.218:6006/static/" + temp_name1,        
        "name":"zzw",        
        "age":20    
    }    
    return jsonify(data)

@app.route('/addmesg', methods=['POST','GET'])
def addmesg():
    print("addmesg")
    img_url = request.form.get('img_url')
    mesg = request.form.get('mesg')
    img_name = img_url.split('/')[-1]
    img_path = "see/webtest/" + img_name
    temp_name = img_name.split('.')[0] + "_encoded.png"
    img_save_path = "see/webtest/" + temp_name

    encodeImg(img_path=img_path, mesg=mesg, img_save_path=img_save_path)
    
    # print(img_url, mesg)


    data = {
        "url":"http://172.25.99.218:6006/static/" + temp_name,        
        "name":"zzw",        
        "age":20    
    }    
    return jsonify(data)

@app.route('/getmesg', methods=['POST','GET'])
def getmesg():
    print("getmesg")
    img_url = request.form.get('img_url')
    print('img_url', img_url)

    img_name = img_url.split('/')[-1]
    img_path = "see/webtest/" + img_name
   
    
    mesg = decodeImg(img_path=img_path)
    # print(img_url, mesg)
    if mesg == None:
        mesg = "error"


    data = {    
        "mesg": mesg,   
    }    
    return jsonify(data)

if __name__ == '__main__':
    # encodeImg(img_path="see/webtest/test.jpg", mesg='asd', img_save_path="see/webtest/test_encoded.png")
    # mesg = decodeImg(img_path="see/webtest/test_encoded.png")
    # print(mesg)

    app.run(host="0.0.0.0", port=6006)