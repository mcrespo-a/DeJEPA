import torch
import math
from src.models.vision_transformer import VisionTransformer

class ProbeMLP(torch.nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=torch.nn.GELU):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SelfAttentionBlock(torch.nn.Module):
    """Pre-norm self-attention block, for the pooler's extra depth."""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=torch.nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = self.SelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = ProbeMLP(dim, int(dim * mlp_ratio))

    class SelfAttention(torch.nn.Module):
        def __init__(self, dim, num_heads, qkv_bias=True):
            super().__init__()
            self.num_heads = num_heads
            self.qkv = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.proj = torch.nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            x = torch.nn.functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
            return self.proj(x.transpose(1, 2).reshape(B, N, C))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class CrossAttentionBlock(torch.nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, norm_layer=torch.nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = self.CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = ProbeMLP(dim, int(dim * mlp_ratio))

    class CrossAttention(torch.nn.Module):
        def __init__(self, dim, num_heads, qkv_bias=True):
            super().__init__()
            self.num_heads = num_heads
            self.q = torch.nn.Linear(dim, dim, bias=qkv_bias)
            self.kv = torch.nn.Linear(dim, dim * 2, bias=qkv_bias)

        def forward(self, q, x):
            """q: [B, Q, D] queries, x: [B, N, D] tokens -> [B, Q, D]"""
            B, Q, C = q.shape
            N = x.shape[1]
            h = self.num_heads
            q = self.q(q).reshape(B, Q, h, C // h).permute(0, 2, 1, 3)
            kv = self.kv(x).reshape(B, N, 2, h, C // h).permute(2, 0, 3, 1, 4)
            q = torch.nn.functional.scaled_dot_product_attention(q, kv[0], kv[1])
            return q.transpose(1, 2).reshape(B, Q, C)

    def forward(self, q, x):
        q = q + self.xattn(q, self.norm1(x))
        return q + self.mlp(self.norm2(q))
    
class AttentivePooler(torch.nn.Module):
    def __init__(self, num_queries=1, embed_dim=768, num_heads=12, mlp_ratio=4.0, depth=1,
                 norm_layer=torch.nn.LayerNorm, init_std=0.02, qkv_bias=True):
        super().__init__()
        self.query_tokens = torch.nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        self.cross_attention_block = CrossAttentionBlock(
            embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
            norm_layer=norm_layer)
        self.blocks = None
        if depth > 1: # default = 2
            self.blocks = torch.nn.ModuleList([
                SelfAttentionBlock(embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                      norm_layer=norm_layer)
                for _ in range(depth - 1)])

        self.init_std = init_std
        torch.nn.init.trunc_normal_(self.query_tokens, std=init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        layer_id = 0
        if self.blocks is not None:
            for layer_id, layer in enumerate(self.blocks):
                rescale(layer.attn.proj.weight.data, layer_id + 1)
                rescale(layer.mlp.fc2.weight.data, layer_id + 1)
        rescale(self.cross_attention_block.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # Self attention blocks
        if self.blocks is not None:
            for blk in self.blocks:
                x = blk(x)
        # Cross attention 
        q = self.query_tokens.expand(x.shape[0], -1, -1)
        return self.cross_attention_block(q, x)


class AttentiveClassifier(torch.nn.Module):
    """AttentivePooler with one query, then Dropout (optional) + Linear.
    probe_dim: when given and != embed_dim, every token is first projected
    LN(embed_dim) -> Linear(embed_dim, probe_dim), shared across tokens, and the
    pooler and the final Linear work at probe_dim. The LayerNorm matters: with
    mean pooling the encoder hands over un-normalised tokens (its final `norm` is
    Identity, see attach_attentive_head).
    """
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, depth=1,
                 norm_layer=torch.nn.LayerNorm, init_std=0.02, qkv_bias=True, num_classes=1000,
                 dropout=0.0, probe_dim=None):
        super().__init__()
        probe_dim = probe_dim or embed_dim
        self.proj = None
        if probe_dim != embed_dim:
            self.proj = torch.nn.Sequential(norm_layer(embed_dim), torch.nn.Linear(embed_dim, probe_dim))
            torch.nn.init.trunc_normal_(self.proj[1].weight, std=init_std)
            torch.nn.init.constant_(self.proj[1].bias, 0)
        self.pooler = AttentivePooler(
            num_queries=1, embed_dim=probe_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            depth=depth, norm_layer=norm_layer, init_std=init_std, qkv_bias=qkv_bias)
        self.dropout = torch.nn.Dropout(dropout) if dropout else torch.nn.Identity()
        self.linear = torch.nn.Linear(probe_dim, num_classes, bias=True)

    def forward(self, x):
        """x: [B, N, embed_dim] tokens -> [B, num_classes] logits"""
        if self.proj is not None:
            x = self.proj(x)                 # [B, N, probe_dim]
        x = self.pooler(x).squeeze(1)        # [B, probe_dim]
        return self.linear(self.dropout(x))


# ---------------------------------------------------------------------------
# I-JEPA classifier
# ---------------------------------------------------------------------------
class IJepaWrapper(VisionTransformer):
    """ijepa-freq's VisionTransformer + mean pooling + Linear head.

    The head reads the mean of the patch tokens (I-JEPA has no CLS token). With
    average_pooling (the default, as MFM's IJepaClassifier) the encoder's final
    `norm` is Identity and a fresh `fc_norm` normalises the pooled vector, so
    the checkpoint's `norm.*` is unused; without it the pretrained `norm` stays
    per token and `fc_norm` is Identity. The head is `self.head`, so
    `head.weight` / `head.1.weight` (Dropout wrapper) / `head.linear.weight`
    (attentive probe) sit where the rest of the scripts expect them.

    attach_attentive_head() swaps that head for an AttentiveClassifier, which
    reads all the patch tokens instead of their mean.
    """

    def __init__(self, num_classes, img_size=224, norm_layer=torch.nn.LayerNorm,
                 average_pooling=True, **kwargs):
        super().__init__(img_size=[img_size], norm_layer=norm_layer, **kwargs)
        if average_pooling:
            self.norm = torch.nn.Identity()
            self.fc_norm = norm_layer(self.embed_dim)
        else:
            self.fc_norm = torch.nn.Identity()
        self.head = torch.nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else torch.nn.Identity()
        if isinstance(self.head, torch.nn.Linear):
            torch.nn.init.trunc_normal_(self.head.weight, std=self.init_std, a=-2., b=2.)
            torch.nn.init.constant_(self.head.bias, 0)
        self.attentive = False   # set by attach_attentive_head

    def no_weight_decay(self):
        return {'pos_embed'}

    def interpolate_pos_encoding(self, x, pos_embed):
        npatch, n = x.shape[1], pos_embed.shape[1]
        if npatch == n:
            return pos_embed
        dim = x.shape[-1]
        src, dst = int(math.sqrt(n)), int(math.sqrt(npatch))
        pos_embed = torch.nn.functional.interpolate(pos_embed.reshape(1, src, src, dim).permute(0, 3, 1, 2),
                                  size=(dst, dst), mode='bicubic', align_corners=False)
        return pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)

    def forward_features(self, x):
        """[B, C, H, W] -> [B, N, D] patch tokens (VisionTransformer.forward, no masks)."""
        return VisionTransformer.forward(self, x)

    def attach_attentive_head(self, num_classes, num_heads, depth=1, dropout=0.0, probe_dim=None,
                              include_cls=False):
        # Borrowed from EchoJEPA.
        attn_dim = probe_dim or self.embed_dim
        if attn_dim % num_heads != 0:
            raise ValueError(f'probe dimension {attn_dim} is not divisible by {num_heads} probe heads')
        if include_cls:
            print(f'warning: include_cls on {type(self).__name__}, which has no cls token')
        self.head = AttentiveClassifier(embed_dim=self.embed_dim, num_heads=num_heads, depth=depth,
                                        norm_layer=torch.nn.LayerNorm, num_classes=num_classes,
                                        dropout=dropout, probe_dim=probe_dim)
        self.fc_norm = torch.nn.Identity()
        self.attentive = True
        return self

    def forward(self, x):
        tokens = self.forward_features(x)              # [B, N, D]
        if self.attentive:
            return self.head(tokens)                   # cross-attention over the patch tokens
        return self.head(self.fc_norm(tokens.mean(dim=1)))
