import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from model.dct_ycbcr import rgb2ycbcr_batch, dct_dxc, idct_dxc, ycbcr2rgb_batch


def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), 
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):              
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)           # (b, n(65), dim*3) ---> 3 * (b, n, dim)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)          # q, k, v   (b, h, n, dim_head(64))

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = self.attend(dots)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))
    
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class ViT_Encoder(nn.Module):
    def __init__(self, *, image_size, message_len, t, patch_size, dim, depth, heads, mlp_dim, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        self.image_height, self.image_width = pair(image_size)
       
        self.t = t
        self.patch_size = patch_size
    
        self.dropout = nn.Dropout(emb_dropout)

        dim = self.t*(self.image_height//patch_size)*(self.image_width//patch_size)
        mlp_dim = dim*2
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.to_latent = nn.Identity()

        self.message_mlp = nn.Sequential(
            nn.Linear(message_len, self.t*(self.image_height//patch_size)*(self.image_width//patch_size))
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, patch_size*patch_size, self.t*(self.image_height//patch_size)*(self.image_width//patch_size)))

    def forward(self, img, message):
        img = rearrange(img, 'b t c h w -> (b t) c h w')
        img_ycbcr = rgb2ycbcr_batch(images=img, cuda=True)/255.
        y_dct = dct_dxc(img_ycbcr[:,0,:,:])
        y_dct = rearrange(y_dct, '(b t) c h w -> b c (t h w)', t=self.t)

        message = message * 2.0 - 1.0
        message = self.message_mlp(message)
        message = message.unsqueeze(1)

        # y_dct_message = torch.cat([y_dct, message], dim=1)
        y_dct_message = y_dct + message
        y_dct_message += self.pos_embedding
        y_dct_message = self.dropout(y_dct_message)
        y_dct_message = self.transformer(y_dct_message)   

        y_dct_trans = y_dct_message #[:,:-1,:]
        y_dct_trans = rearrange(y_dct_trans, 'b c (t h w) -> (b t) c h w', t=self.t, h=self.image_height//self.patch_size)

        y_idct = idct_dxc(y_dct_trans) 
        image_dct_ycbcr = torch.cat([y_idct.unsqueeze(1), (img_ycbcr[:,1,:,:]).unsqueeze(1), (img_ycbcr[:,2,:,:]).unsqueeze(1)], dim=1) * 255.
        im = ycbcr2rgb_batch(image_dct_ycbcr, cuda=True)
        im = rearrange(im, '(b t) c h w -> b t c h w', t=self.t) 

        return im


class ViT_Decoder(nn.Module):
    def __init__(self, *, image_size, message_len, t, patch_size, dim, depth, heads, mlp_dim, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        self.image_height, self.image_width = pair(image_size)
        self.t = t
        self.patch_size = patch_size
    
        self.dropout = nn.Dropout(emb_dropout)

        dim = self.t*(self.image_height//patch_size)*(self.image_width//patch_size)
        mlp_dim = dim*2
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pos_embedding = nn.Parameter(torch.randn(1, patch_size*patch_size, self.t*(self.image_height//patch_size)*(self.image_width//patch_size)))

        # self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        self.to_latent = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(dim, message_len),
            nn.ReLU(inplace=True),
            nn.Linear(message_len, message_len)
        )

    def forward(self, img):
        img = rearrange(img, 'b t c h w -> (b t) c h w')
        img_ycbcr = rgb2ycbcr_batch(images=img, cuda=True)/255.
        y_dct = dct_dxc(img_ycbcr[:,0,:,:])
        y_dct = rearrange(y_dct, '(b t) c h w -> b c (t h w)', t=self.t)

        # cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=y_dct.shape[0])
        # y_dct = torch.cat((cls_tokens, y_dct), dim=1)          

        y_dct += self.pos_embedding
        y_dct = self.dropout(y_dct)
        y_dct = self.transformer(y_dct)   

        y_dct0 = torch.mean(y_dct, dim=1)  # b c (t h w)
        message = self.to_latent(y_dct0)

        return torch.sigmoid(message)




class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes=None, dim, depth, heads, mlp_dim, pool='cls', channels=1, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert  image_height % patch_height ==0 and image_width % patch_width == 0

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}

        self.to_split = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> (b h w) c p1 p2', p1=patch_height, p2=patch_width),
        )

        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(4, 8, 5, 2, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            # nn.Conv2d(8, 16, 5, 1, padding=2),
            # nn.BatchNorm2d(16),
            # nn.ReLU(inplace=True),
            Rearrange('(b h w) c p1 p2 -> b (h w) (p1 p2 c)', h=3, w=3),
            nn.Linear(5000, dim)
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches+0, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))					# nn.Parameter()定义可学习参数
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.sm = nn.LogSoftmax(dim=1)

        # self.mlp_head = nn.Sequential(
        #     nn.LayerNorm(dim),
        #     nn.Linear(dim, num_classes)
        # )

    def forward(self, img):
        img = self.to_split(img)
        img = img[:,:,14:14+100,14:14+100]
        img = dwt(img)

        x = self.to_patch_embedding(img)        # b c (h p1) (w p2) -> b (h w) (p1 p2 c) -> b (h w) dim
        b, n, _ = x.shape           # b表示batchSize, n表示每个块的空间分辨率, _表示一个块内有多少个值

        # cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)  # self.cls_token: (1, 1, dim) -> cls_tokens: (batchSize, 1, dim)  
        # x = torch.cat((cls_tokens, x), dim=1)               # 将cls_token拼接到patch token中去   (b, 65, dim)

        # print(x.shape)
        x += self.pos_embedding[:, :(n+0)]                  # 加位置嵌入（直接加）      (b, 65, dim)
        x = self.dropout(x)

        x = self.transformer(x)                                                 # (b, 65, dim)
        # print("transformer：", x.shape)

        x = x.mean(dim=2) # if self.pool == 'mean' else x[:, :, 0]                   # (b, dim)
        # x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)                                                   # Identity (b, dim)
        # print(x.shape)

        # return torch.sigmoid(x)                                                 #  (b, num_classes)
        # return F.softmax(x,dim=1)

        # x = self.mlp_head(x)

        return self.sm(x)



if __name__ == '__main__':

    model_vit = ViT(
            image_size = 384,
            patch_size = 128,
            dim = 1024,
            num_classes = 9,
            depth = 6,
            heads = 16,
            mlp_dim = 2048,
            dropout = 0.1,
            emb_dropout = 0.1
        )

    img = torch.randn(16, 1, 384, 384)

    preds = model_vit(img) 

    print(preds.shape)  # (16, 1000)
    print(preds)
    print(torch.argmax(preds, dim=1))


    # img = torch.randn(16, 1, 384, 384)
    # imgs = rearrange(img, 'b c (h p1) (w p2) -> b (h w) c p1 p2', p1=128, p2=128)
    # print(imgs.shape)

