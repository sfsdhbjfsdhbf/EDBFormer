import torch.nn as nn
from model.cvt_encoder_2  import Encoder
from model.cvt_decoder_2 import Decoder

class EncoderDecoder(nn.Module):
    """
    Combines Encoder->Noiser->Decoder into single pipeline.
    The input is the cover image and the watermark message. The module inserts the watermark into the image
    (obtaining encoded_image), then applies Noise layers (obtaining noised_image), then passes the noised_image
    to the Decoder which tries to recover the watermark (called decoded_message). The module outputs
    a three-tuple: (encoded_image, noised_image, decoded_message)
    """
    def __init__(self, FLAGS):

        super(EncoderDecoder, self).__init__()
        self.encoder = Encoder(FLAGS)
        self.decoder = Decoder(FLAGS)
    def forward(self, image, message,necst, identity=False, noiser=None,):

        if identity is False:
            # redundant_message = necst.encode(message)
            # encoded_image = self.encoder(image, redundant_message)
            # adv_image = ddim.unet(encoded_image, timestep)['sample']
            # adv_redundant_decoded_message = self.decoder(adv_image)
            # redundant_decoded_message = self.decoder(encoded_image)
            # return encoded_image, adv_image, redundant_decoded_message, adv_redundant_decoded_message
            pass
        else:
            encoded_image = self.encoder(image, message)
            if noiser is not None:
                noised_and_cover = noiser([encoded_image, image])
                noised_image = noised_and_cover[0]
                decoded_message = self.decoder(noised_image)
            else:
                decoded_message = self.decoder(encoded_image)

            return encoded_image, decoded_message

