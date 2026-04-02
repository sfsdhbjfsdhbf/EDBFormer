import sys

sys.path.append("PerceptualSimilarity\\")
import os
import utils
import torch
import numpy as np
from torch import nn
import torchgeometry
from kornia import color
import torch.nn.functional as F
from torchvision import transforms
class Dense(nn.Module):
    def __init__(self, in_features, out_features, activation='relu', kernel_initializer='he_normal'):
        super(Dense, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.kernel_initializer = kernel_initializer

        self.linear = nn.Linear(in_features, out_features)
        # initialization
        if kernel_initializer == 'he_normal':
            nn.init.kaiming_normal_(self.linear.weight)
        else:
            raise NotImplementedError

    def forward(self, inputs):
        outputs = self.linear(inputs)
        if self.activation is not None:
            if self.activation == 'relu':
                outputs = nn.ReLU(inplace=True)(outputs)
        return outputs


class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, activation='relu', strides=1):
        super(Conv2D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.activation = activation
        self.strides = strides

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, strides, int((kernel_size - 1) / 2))
        # default: using he_normal as the kernel initializer
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, inputs):
        outputs = self.conv(inputs)
        if self.activation is not None:
            if self.activation == 'relu':
                outputs = nn.ReLU(inplace=True)(outputs)
            else:
                raise NotImplementedError
        return outputs


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, input):
        return input.view(input.size(0), -1)

class SpatialTransformerNetwork(nn.Module):
    def __init__(self):
        super(SpatialTransformerNetwork, self).__init__()
        self.localization = nn.Sequential(
            Conv2D(3, 32, 3, strides=2, activation='relu'),
            Conv2D(32, 64, 3, strides=2, activation='relu'),
            Conv2D(64, 128, 3, strides=2, activation='relu'),
            Flatten(),
            Dense(320000, 128, activation='relu'),
            nn.Linear(128, 6)
        )
        self.localization[-1].weight.data.fill_(0)
        self.localization[-1].bias.data = torch.FloatTensor([1, 0, 0, 0, 1, 0])

    def forward(self, image):
        theta = self.localization(image)
        theta = theta.view(-1, 2, 3)
        grid = F.affine_grid(theta, image.size(), align_corners=False)
        transformed_image = F.grid_sample(image, grid, align_corners=False)
        return transformed_image


class StegaStampEncoder(nn.Module):
    def __init__(self, height, width):
        super(StegaStampEncoder, self).\
            __init__()
        self.secret_dense = torch.nn.Sequential(torch.nn.Linear(in_features=input_features, out_features=7500, bias=False), torch.nn.ReLU())

        self.conv1 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())
        self.conv1_2 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())

        self.conv2 = Conv2D(32, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')
        self.conv2_2 = Conv2D(32, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')

        self.conv3 = Conv2D(64, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')
        self.conv3_2 = Conv2D(64, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')

        self.conv4 = Conv2D(128, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')
        self.conv4_2 = Conv2D(128, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')

        self.conv5 = Conv2D(256, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')
        self.conv5_2 = Conv2D(256, 3, activation='relu', strides=2, padding='same', kernel_initializer='he_normal')

        self.up6 = torch.nn.Sequential(torch.nn.Conv2d(128, 128, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv6 = torch.nn.Sequential(torch.nn.Conv2d(128, 128, 3, padding='same', bias=False), torch.nn.ReLU())
        self.up6_2 = torch.nn.Sequential(torch.nn.Conv2d(128, 128, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv6_2 = torch.nn.Sequential(torch.nn.Conv2d(128, 128, 3, padding='same', bias=False), torch.nn.ReLU())

        self.up7 = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv7 = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 3, padding='same', bias=False), torch.nn.ReLU())
        self.up7_2 = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv7_2 = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 3, padding='same', bias=False), torch.nn.ReLU())

        self.up8 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv8 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())
        self.up8_2 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv8_2 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())

        self.up9 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv9 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())
        self.up9_2 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 2, padding='same', bias=False), torch.nn.ReLU())
        self.conv9_2 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())

        self.conv10 = torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding='same', bias=False), torch.nn.ReLU())
        self.residual = Conv2D(3, 1, activation=None, padding='same', kernel_initializer='he_normal')
        self.residual_2 = Conv2D(3, 1, activation=None, padding='same', kernel_initializer='he_normal')

    def call(self, inputs):
        secret, image = inputs
        secret = secret - .5
        image = image - .5

        secret = self.secret_dense(secret)
        secret = Reshape((50, 50, 3))(secret)
        secret_enlarged = UpSampling2D(size=(8,8))(secret)

        inputs = concatenate([secret_enlarged, image], axis=-1)
        conv1 = self.conv1(inputs)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)
        conv5 = self.conv5(conv4)
        up6 = self.up6(UpSampling2D(size=(2,2))(conv5))
        merge6 = concatenate([conv4,up6], axis=3)
        conv6 = self.conv6(merge6)
        up7 = self.up7(UpSampling2D(size=(2,2))(conv6))
        merge7 = concatenate([conv3,up7], axis=3)
        conv7 = self.conv7(merge7)
        up8 = self.up8(UpSampling2D(size=(2,2))(conv7))
        merge8 = concatenate([conv2,up8], axis=3)
        conv8 = self.conv8(merge8)
        up9 = self.up9(UpSampling2D(size=(2,2))(conv8))
        merge9 = concatenate([conv1,up9,inputs], axis=3)
        conv9 = self.conv9(merge9)
        residual = self.residual(conv9)

        conv1_2 = self.conv1_2(inputs)
        conv2_2 = self.conv2_2(conv1_2)
        conv3_2 = self.conv3_2(conv2_2)
        conv4_2 = self.conv4_2(conv3_2)
        conv5_2 = self.conv5_2(conv4_2)
        up6_2 = self.up6_2(UpSampling2D(size=(2,2))(conv5_2))
        merge6_2 = concatenate([conv4_2,up6_2], axis=3)
        conv6_2 = self.conv6_2(merge6_2)
        up7_2 = self.up7_2(UpSampling2D(size=(2,2))(conv6_2))
        merge7_2 = concatenate([conv3_2,up7_2], axis=3)
        conv7_2 = self.conv7_2(merge7_2)
        up8_2 = self.up8_2(UpSampling2D(size=(2,2))(conv7_2))
        merge8_2 = concatenate([conv2_2,up8_2], axis=3)
        conv8_2 = self.conv8_2(merge8_2)
        up9_2 = self.up9_2(UpSampling2D(size=(2,2))(conv8_2))
        merge9_2 = concatenate([conv1_2,up9_2,inputs], axis=3)
        conv9_2 = self.conv9(merge9_2)
        residual_2 = self.residual_2(conv9_2)
        return residual,residual_2

class StegaStampDecoder(Layer):
    def __init__(self, secret_size, height, width):
        super(StegaStampDecoder, self).__init__()
        self.height = height
        self.width = width
        self.stn_params = Sequential([
            Conv2D(32, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(64, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(128, (3, 3), strides=2, activation='relu', padding='same'),
            Flatten(),
            Dense(128, activation='relu')
        ])
        initial = np.array([[1., 0, 0], [0, 1., 0]])
        initial = initial.astype('float32').flatten()

        self.W_fc1 = torch.Variable(torch.zeros([128, 6]), name='W_fc1')
        self.b_fc1 = torch.Variable(initial_value=initial, name='b_fc1')

        self.decoder = Sequential([
            Conv2D(32, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(32, (3, 3), activation='relu', padding='same'),
            Conv2D(64, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            Conv2D(64, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(128, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(128, (3, 3), strides=2, activation='relu', padding='same'),
            Flatten(),
            Dense(512, activation='relu'),
            Dense(secret_size)
        ])

    def call(self, image):
        image = image - .5
        stn_params = self.stn_params(image)
        x = torch.matmul(stn_params, self.W_fc1) + self.b_fc1
        transformed_image = stn_transformer(image, x, [self.height, self.width, 3])
        return self.decoder(transformed_image)

class Discriminator(Layer):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = Sequential([
            Conv2D(8, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(16, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(32, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(64, (3, 3), strides=2, activation='relu', padding='same'),
            Conv2D(1, (3, 3), activation=None, padding='same')
        ])

    def call(self, image):
            x = image - .5
            x = self.model(x)
            output = torch.reduce_mean(x)
            return output, x


def jnd(images):
    G1 = torch.Variable([[0,0,0,0,0],
                      [1,3,8,3,1],
                      [0,0,0,0,0],
                      [-1,-3,-8,-3,-1],
                      [0,0,0,0,0]],dtype=torch.float32)
    z = torch.zeros_like(G1)
    f1 = torch.reshape(torch.stack([G1, z, z, z, G1, z, z, z, G1], -1), [5, 5, 3, 3])
    g1 = torch.nn.conv2d(images,f1,[ 1, 1, 1, 1],padding='SAME')
    G2 = torch.Variable([[0,0,1,0,0],
                      [0,8,3,8,0],
                      [1,3,0,-3,-1],
                      [0,0,-3,0,0],
                      [0,0,-1,0,0]],dtype=torch.float32)
    f2 = torch.reshape(torch.stack([G2, z, z, z, G2, z, z, z, G2], -1), [5, 5, 3, 3])
    g2 = torch.nn.conv2d(images,f2,[ 1, 1, 1, 1],padding='SAME')/16
    G3 = torch.transpose(G2)
    G4 = torch.transpose(G1)
    f3 = torch.reshape(torch.stack([G3, z, z, z, G3, z, z, z, G3], -1), [5, 5, 3, 3])
    f4 = torch.reshape(torch.stack([G4, z, z, z, G4, z, z, z, G4], -1), [5, 5, 3, 3])
    g3 = torch.nn.conv2d(images,f3,[ 1, 1, 1, 1],padding='SAME')/16
    g4 = torch.nn.conv2d(images,f4,[ 1, 1, 1, 1],padding='SAME')
    B = torch.Variable([[1,1,1,1,1],
                      [1,2,2,2,1],
                      [1,2,0,2,1],
                      [1,2,2,2,1],
                      [1,1,1,1,1]],dtype=torch.float32)
    f5 = torch.reshape(torch.stack([B, z, z, z, B, z, z, z, B], -1), [5, 5, 3, 3])
    im_bg = torch.nn.conv2d(images,f5,[ 1, 1, 1, 1],padding='SAME')/32
    im_mg = torch.maximum(torch.maximum(torch.maximum(torch.abs(g1),torch.abs(g2)),torch.abs(g3)),torch.abs(g4))
    lamuda = 1/2
    T0 = 17
    Gama = 3/128
    im_afa = im_bg*0.0001+0.115
    im_beta = lamuda-im_bg*0.1
    im_f1 = im_mg*im_afa+im_beta
    im_f2_1 = (im_bg-127)*Gama+3
    im_f2_2 = T0*(1-(im_bg/127)**(1/2))+3
    im_f2 = torch.where(im_bg >127, x=im_f2_1, y=im_f2_2)
    im_JND = 2*(im_f1+3)+im_f2
    jnd = (im_JND-torch.reduce_min(im_JND))/(torch.reduce_max(im_JND)-torch.reduce_min(im_JND))
    return jnd

def transform_net(encoded_image, args, global_step):
    sh = torch.shape(encoded_image)

    ramp_fn = lambda ramp : torch.minimum(torch.to_float(global_step) / ramp, 1.)

    rnd_bri = ramp_fn(args.rnd_bri_ramp) * args.rnd_bri
    rnd_hue = ramp_fn(args.rnd_hue_ramp) * args.rnd_hue
    rnd_brightness = utils.get_rnd_brightness_tf(rnd_bri, rnd_hue, args.batch_size)

    jpeg_quality = 100. - torch.random.uniform([]) * ramp_fn(args.jpeg_quality_ramp) * (100.-args.jpeg_quality)
    jpeg_factor = torch.cond(torch.less(jpeg_quality, 50), lambda: 5000. / jpeg_quality, lambda: 200. - jpeg_quality * 2) / 100. + .0001

    rnd_noise = torch.random.uniform([]) * ramp_fn(args.rnd_noise_ramp) * args.rnd_noise

    contrast_low = 1. - (1. - args.contrast_low) * ramp_fn(args.contrast_ramp)
    contrast_high = 1. + (args.contrast_high - 1.) * ramp_fn(args.contrast_ramp)
    contrast_params = [contrast_low, contrast_high]

    rnd_sat = torch.random.uniform([]) * ramp_fn(args.rnd_sat_ramp) * args.rnd_sat

    # blur
    f = utils.random_blur_kernel(probs=[.25,.25], N_blur=7,
                           sigrange_gauss=[1.,3.], sigrange_line=[.25,1.], wmin_line=3)
    encoded_image = torch.nn.conv2d(encoded_image, f, [1,1,1,1], padding='SAME')

    noise = torch.random_normal(shape=torch.shape(encoded_image), mean=0.0, stddev=rnd_noise, dtype=torch.float32)
    encoded_image = encoded_image + noise
    encoded_image = torch.clip_by_value(encoded_image, 0, 1)

    contrast_scale = torch.random_uniform(shape=[torch.shape(encoded_image)[0]], minval=contrast_params[0], maxval=contrast_params[1])
    contrast_scale = torch.reshape(contrast_scale, shape=[torch.shape(encoded_image)[0],1,1,1])

    encoded_image = encoded_image * contrast_scale
    encoded_image = encoded_image + rnd_brightness
    encoded_image = torch.clip_by_value(encoded_image, 0, 1)


    encoded_image_lum = torch.expand_dims(torch.reduce_sum(encoded_image * torch.constant([.3,.6,.1]), axis=3), 3)
    encoded_image = (1 - rnd_sat) * encoded_image + rnd_sat * encoded_image_lum

    encoded_image = torch.reshape(encoded_image, [-1,400,400,3])
    if not args.no_jpeg:
        encoded_image = utils.jpeg_compress_decompress(encoded_image, rounding=utils.round_only_at_0, factor=jpeg_factor, downsample_c=True)

    summaries = [torch.summary.scalar('transformer/rnd_bri', rnd_bri),
                 torch.summary.scalar('transformer/rnd_sat', rnd_sat),
                 torch.summary.scalar('transformer/rnd_hue', rnd_hue),
                 torch.summary.scalar('transformer/rnd_noise', rnd_noise),
                 torch.summary.scalar('transformer/contrast_low', contrast_low),
                 torch.summary.scalar('transformer/contrast_high', contrast_high),
                 torch.summary.scalar('transformer/jpeg_quality', jpeg_quality)]

    return encoded_image, summaries


def get_secret_acc(secret_true,secret_pred):
    with torch.variable_scope("acc"):
        secret_pred = torch.round(torch.sigmoid(secret_pred))
        correct_pred = torch.to_int64(torch.shape(secret_pred)[1]) - torch.count_nonzero(secret_pred - secret_true, axis=1)

        str_acc = 1.0 - torch.count_nonzero(correct_pred - torch.to_int64(torch.shape(secret_pred)[1])) / torch.size(correct_pred, out_type=torch.int64)

        bit_acc = torch.reduce_sum(correct_pred) / torch.size(secret_pred, out_type=torch.int64)
        return bit_acc, str_acc

def build_model(encoder,
                decoder,
                discriminator,
                secret_input,
                image_input,
                l2_edge_gain,
                borders,
                secret_size,
                M,
                loss_scales,
                yuv_scales,
                args,
                global_step):

    input_warped = tfa.image.transform(image_input, M[:,1,:], interpolation='BILINEAR')
    mask_warped = tfa.image.transform(torch.ones_like(input_warped), M[:,1,:], interpolation='BILINEAR')
    input_warped += (1-mask_warped) * image_input
    
    input_jnd = jnd(image_input)
    
    residual_warped,residual_warped_2 = encoder((secret_input, input_warped))

    encoded_warped = residual_warped + input_warped
    encoded_warped_2 = -residual_warped_2 + input_warped

    residual = tfa.image.transform(residual_warped, M[:,0,:], interpolation='BILINEAR')
    residual_2 = tfa.image.transform(residual_warped_2, M[:,0,:], interpolation='BILINEAR')

    if borders == 'no_edge':

        encoded_image = image_input + residual
        encoded_image_2 = image_input - residual_2
    elif borders == 'black':

        encoded_image = residual_warped + input_warped
        encoded_image_2 = -residual_warped_2 + input_warped

        encoded_image = tfa.image.transform(encoded_image, M[:,0,:], interpolation='BILINEAR')
        encoded_image_2 = tfa.image.transform(encoded_image_2, M[:,0,:], interpolation='BILINEAR')

        input_unwarped = tfa.image.transform(input_warped, M[:,0,:], interpolation='BILINEAR')

    elif borders.startswith('random'):
        mask = tfa.image.transform(torch.ones_like(residual), M[:,0,:], interpolation='BILINEAR')
        mask_2 = tfa.image.transform(torch.ones_like(residual_2), M[:,0,:], interpolation='BILINEAR')

        encoded_image = residual_warped + input_warped
        encoded_image_2 = -residual_warped_2 + input_warped

        encoded_image = tfa.image.transform(encoded_image, M[:,0,:], interpolation='BILINEAR')
        encoded_image_2 = tfa.image.transform(encoded_image_2, M[:,0,:], interpolation='BILINEAR')

        input_unwarped = tfa.image.transform(input_warped, M[:,0,:], interpolation='BILINEAR')
        ch = 3 if borders.endswith('rgb') else 1
        encoded_image += (1-mask) * torch.ones_like(residual) * torch.random.uniform([ch])
        encoded_image_2 += (1-mask_2) * torch.ones_like(residual_2) * torch.random.uniform([ch])

    elif borders == 'white':
        mask = tfa.image.transform(torch.ones_like(residual), M[:,0,:], interpolation='BILINEAR')
        mask_2 = tfa.image.transform(torch.ones_like(residual_2), M[:,0,:], interpolation='BILINEAR')

        encoded_image = residual_warped + input_warped
        encoded_image_2 = -residual_warped_2 + input_warped

        encoded_image = tfa.image.transform(encoded_image, M[:,0,:], interpolation='BILINEAR')
        encoded_image_2 = tfa.image.transform(encoded_image_2, M[:,0,:], interpolation='BILINEAR')

        input_unwarped = tfa.image.transform(input_warped, M[:,0,:], interpolation='BILINEAR')
        encoded_image += (1-mask) * torch.ones_like(residual)
        encoded_image_2 += (1-mask_2) * torch.ones_like(residual_2)

    elif borders == 'image':
        mask = tfa.image.transform(torch.ones_like(residual), M[:,0,:], interpolation='BILINEAR')
        mask_2 = tfa.image.transform(torch.ones_like(residual_2), M[:,0,:], interpolation='BILINEAR')

        encoded_image = residual_warped + input_warped
        encoded_image_2 = -residual_warped_2 + input_warped

        encoded_image = tfa.image.transform(encoded_image, M[:,0,:], interpolation='BILINEAR')
        encoded_image_2 = tfa.image.transform(encoded_image_2, M[:,0,:], interpolation='BILINEAR')

        encoded_image += (1-mask) * torch.manip.roll(image_input, shift=1, axis=0)
        encoded_image_2 += (1-mask_2) * torch.manip.roll(image_input, shift=1, axis=0)

    if borders == 'no_edge':
        D_output_real, _ = discriminator(image_input)
        D_output_fake, D_heatmap = discriminator(encoded_image)
    else:
        D_output_real, _ = discriminator(input_warped)
        D_output_fake, D_heatmap = discriminator(encoded_warped)


    p = np.random.rand(1)
    merged_image = (p*encoded_image)+(1-p)*encoded_image_2

    transformed_image, transform_summaries = transform_net(encoded_image, args, global_step)
    transformed_image_2, transform_summaries_2 = transform_net(encoded_image_2, args, global_step)
    transformed_image_3, transform_summaries_3 = transform_net(merged_image, args, global_step)

    decoded_secret = decoder(transformed_image)
    decoded_secret_2 = decoder(transformed_image_2)
    decoded_secret_3 = decoder(merged_image)

    bit_acc, str_acc = get_secret_acc(secret_input, decoded_secret)
    bit_acc_2, str_acc_2 = get_secret_acc(secret_input, decoded_secret_2)
    bit_acc_3, str_acc_3 = get_secret_acc(secret_input, decoded_secret_3)


    #lpips_loss_op = torch.reduce_mean(lpips_tf.lpips(image_input, encoded_image))+torch.reduce_mean(lpips_tf.lpips(image_input, encoded_image_2))+torch.reduce_mean(lpips_tf.lpips(image_input, (encoded_image+encoded_image_2)/2))+torch.reduce_mean(lpips_tf.lpips(residual, residual_2))
    lpips_loss_op = torch.reduce_mean(lpips_tf.lpips(image_input, encoded_image))+torch.reduce_mean(lpips_tf.lpips(image_input, encoded_image_2))+torch.reduce_mean(lpips_tf.lpips(image_input, (encoded_image+encoded_image_2)/2))

    #JND_loss_op = torch.reduce_mean(lpips_tf.lpips(0.1*(input_jnd), (encoded_image-encoded_image_2)/2))
    JND_loss_op = torch.reduce_mean(lpips_tf.lpips(0.1*(input_jnd), residual))
    JND_loss_op_2 = torch.reduce_mean(lpips_tf.lpips(0.1*(input_jnd), residual_2))

    secret_loss_op = torch.losses.sigmoid_cross_entropy(secret_input, decoded_secret)+torch.losses.sigmoid_cross_entropy(secret_input, decoded_secret_2)+torch.losses.sigmoid_cross_entropy(secret_input, decoded_secret_3)

    size = (int(image_input.shape[1]),int(image_input.shape[2]))
    gain = 10
    falloff_speed = 4 # Cos dropoff that reaches 0 at distance 1/x into image
    falloff_im = np.ones(size)
    for i in range(int(falloff_im.shape[0]/falloff_speed)):
        falloff_im[-i,:] *= (np.cos(4*np.pi*i/size[0]+np.pi)+1)/2
        falloff_im[i,:] *= (np.cos(4*np.pi*i/size[0]+np.pi)+1)/2
    for j in range(int(falloff_im.shape[1]/falloff_speed)):
        falloff_im[:,-j] *= (np.cos(4*np.pi*j/size[0]+np.pi)+1)/2
        falloff_im[:,j] *= (np.cos(4*np.pi*j/size[0]+np.pi)+1)/2
    falloff_im = 1-falloff_im
    falloff_im = torch.convert_to_tensor(falloff_im, dtype=torch.float32)
    falloff_im *= l2_edge_gain

    encoded_image_yuv = torch.image.rgb_to_yuv(encoded_image)
    encoded_image_yuv_2 = torch.image.rgb_to_yuv(encoded_image_2)
    encoded_image_yuv_3 = torch.image.rgb_to_yuv(merged_image)
    encoded_image_yuv_merged = torch.image.rgb_to_yuv((encoded_image_2+encoded_image)/2)

    image_input_yuv = torch.image.rgb_to_yuv(image_input)
    im_diff = encoded_image_yuv-image_input_yuv
    im_diff_2 = encoded_image_yuv_2-image_input_yuv
    im_diff_3 = encoded_image_yuv_merged-image_input_yuv
    im_diff_4 = encoded_image_yuv_3-image_input_yuv


    im_diff += im_diff * torch.expand_dims(falloff_im, axis=[-1])
    im_diff_2 += im_diff_2 * torch.expand_dims(falloff_im, axis=[-1])
    im_diff_3 += im_diff_3 * torch.expand_dims(falloff_im, axis=[-1])
    im_diff_4 += im_diff_4 * torch.expand_dims(falloff_im, axis=[-1])

    yuv_loss_op = torch.reduce_mean(torch.square(im_diff), axis=[0,1,2])+torch.reduce_mean(torch.square(im_diff_2), axis=[0,1,2])+torch.reduce_mean(torch.square(im_diff_3), axis=[0,1,2])+torch.reduce_mean(torch.square(im_diff_4), axis=[0,1,2])
    
    image_loss_op = torch.tensordot(yuv_loss_op, yuv_scales, axes=1)

    D_loss = D_output_real - D_output_fake
    G_loss = D_output_fake

    loss_op = loss_scales[0]*image_loss_op + loss_scales[4]*JND_loss_op + loss_scales[4]*JND_loss_op_2 + loss_scales[1]*lpips_loss_op + loss_scales[2]*secret_loss_op
    if not args.no_gan:
        loss_op += loss_scales[3]*G_loss

    summary_op = torch.summary.merge([
        torch.summary.scalar('bit_acc', bit_acc, family='train'),
        torch.summary.scalar('bit_acc_2', bit_acc_2, family='train'),
        torch.summary.scalar('bit_acc_3', bit_acc_3, family='train'),
        torch.summary.scalar('str_acc', str_acc, family='train'),
        torch.summary.scalar('str_acc_2', str_acc_2, family='train'),
        torch.summary.scalar('str_acc_3', str_acc_3, family='train'),
        torch.summary.scalar('loss', loss_op, family='train'),
        torch.summary.scalar('image_loss', image_loss_op, family='train'),
        torch.summary.scalar('lpip_loss', lpips_loss_op, family='train'),
        torch.summary.scalar('JND_loss', JND_loss_op, family='train'),
        torch.summary.scalar('JND_loss_2', JND_loss_op_2, family='train'),
        torch.summary.scalar('G_loss', G_loss, family='train'),
        torch.summary.scalar('secret_loss', secret_loss_op, family='train'),
        torch.summary.scalar('dis_loss', D_loss, family='train'),
        torch.summary.scalar('Y_loss', yuv_loss_op[0], family='color_loss'),
        torch.summary.scalar('U_loss', yuv_loss_op[1], family='color_loss'),
        torch.summary.scalar('V_loss', yuv_loss_op[2], family='color_loss'),
    ] + transform_summaries + transform_summaries_2)

    image_summary_op = torch.summary.merge([
        image_to_summary(image_input, 'image_input', family='input'),
        image_to_summary(input_warped, 'image_warped', family='input'),
        image_to_summary(encoded_warped, 'encoded_warped', family='encoded'),
        image_to_summary(input_jnd, 'input_JND', family='input'),

        image_to_summary(residual_warped+.5, 'residual', family='encoded'),
        image_to_summary(residual_warped_2+.5, 'residual_2', family='encoded'),

        image_to_summary(encoded_image, 'encoded_image', family='encoded'),
        image_to_summary(encoded_image_2, 'encoded_image_2', family='encoded'),

        image_to_summary(merged_image, 'merged_image', family='encoded'),

        image_to_summary((encoded_image_2+encoded_image)/2, 'average', family='average'),
        image_to_summary(transformed_image, 'transformed_image', family='transformed'),
        image_to_summary(D_heatmap, 'discriminator', family='losses'),
    ])

    return loss_op, secret_loss_op, D_loss, summary_op, image_summary_op, bit_acc

def image_to_summary(image, name, family='train'):
    image = torch.clip_by_value(image, 0, 1)
    image = torch.cast(image * 255, dtype=torch.uint8)
    summary = torch.summary.image(name,image,max_outputs=1,family=family)
    return summary

def prepare_deployment_hiding_graph(encoder, secret_input, image_input):

    residual,residual_2 = encoder((secret_input, image_input))

    encoded_image = residual + image_input
    encoded_image_2 = -residual_2 + image_input
    encoded_image = torch.clip_by_value(encoded_image, 0, 1)
    encoded_image_2 = torch.clip_by_value(encoded_image_2, 0, 1)
    return encoded_image, encoded_image_2,residual,residual_2 

def prepare_deployment_reveal_graph(decoder, image_input):
    decoded_secret =  decoder(image_input)

    return torch.round(torch.sigmoid(decoded_secret))