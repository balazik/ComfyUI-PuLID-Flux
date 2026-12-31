"""Run from the repository root with torch and the EVA-CLIP dependencies installed:
python -m unittest discover -s tests -p 'test_attention_device_fallback.py'
"""
import unittest
from unittest.mock import Mock, patch

import torch

from eva_clip import eva_vit_model, transformer


class TestAttentionFallback(unittest.TestCase):
    def check_model(self, model, inputs, kwargs, *, use_sdpa, device, dtype=torch.float32):
        # Existing explicit attention is the reference, including mask semantics.
        torch.manual_seed(42)
        model = model.to(device=device, dtype=dtype).eval()
        inputs = tuple(x.to(device=device, dtype=dtype) for x in inputs)
        kwargs = {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
                  for key, value in kwargs.items()}
        fake_xops = Mock()
        fake_xops.memory_efficient_attention.side_effect = AssertionError(
            "xformers must not be used for CPU or MPS tensors"
        )
        with torch.no_grad():
            model.xattn = False
            expected = model(*inputs, **kwargs)
            model.xattn = True
            for installed in (False, True):
                with self.subTest(model=type(model).__module__ + "." + type(model).__name__,
                                  masked=bool(kwargs), device=device, installed=installed):
                    with (
                        patch.object(eva_vit_model, "XFORMERS_IS_AVAILBLE", installed),
                        patch.object(eva_vit_model, "xops", fake_xops, create=True),
                        patch.object(transformer, "xops", fake_xops if installed else None),
                        patch.object(torch.nn.functional, "scaled_dot_product_attention",
                                     wraps=torch.nn.functional.scaled_dot_product_attention) as sdpa,
                    ):
                        actual = model(*inputs, **kwargs)
                        again = model(*inputs, **kwargs)
                        self.assertEqual(actual.shape, expected.shape)
                        if dtype == torch.bfloat16:
                            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
                        else:
                            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                        torch.testing.assert_close(actual, again)
                        fake_xops.memory_efficient_attention.assert_not_called()
                        self.assertEqual(sdpa.call_count, 2 if use_sdpa else 0)
                        if use_sdpa:
                            self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.0)

    def check_device(self, device):
        torch.manual_seed(7)
        # Token count deliberately differs from the number of heads.
        vision_input = torch.randn(2, 5, 12)
        vision_mask = torch.tensor([[True, False, True, True, False],
                                    [True, True, False, False, True]])
        rel_bias = torch.randn(3, 5, 5)
        vision = eva_vit_model.Attention(12, num_heads=3, qk_scale=0.37,
                                         xattn=True, attn_drop=0.4)
        self.check_model(vision, (vision_input,), {}, use_sdpa=True, device=device)
        self.check_model(vision, (vision_input,), {"attn_mask": vision_mask,
                                                  "rel_pos_bias": rel_bias},
                         use_sdpa=False, device=device)

        text_input = torch.randn(5, 2, 12)
        blocked = torch.ones(5, 5, dtype=torch.bool).triu(1)
        text = transformer.Attention(12, num_heads=3, xattn=True, attn_drop=0.4)
        self.check_model(text, (text_input,), {}, use_sdpa=True, device=device)
        self.check_model(text, (text_input,), {"attn_mask": blocked},
                         use_sdpa=False, device=device)

        query = torch.randn(4, 2, 12)
        key = torch.randn(7, 2, 12)
        value = torch.randn(7, 2, 12)
        cross = transformer.CustomAttention(12, num_heads=3, xattn=True,
                                             scaled_cosine=False, attn_drop=0.4)
        self.check_model(cross, (query, key, value), {}, use_sdpa=True, device=device)
        cross_mask = torch.zeros(4, 7)
        cross_mask[:, -2:] = float("-inf")
        self.check_model(cross, (query, key, value), {"attn_mask": cross_mask},
                         use_sdpa=False, device=device)
        cosine = transformer.CustomAttention(12, num_heads=3, xattn=True,
                                              scaled_cosine=True, attn_drop=0.4)
        self.check_model(cosine, (query, key, value), {},
                         use_sdpa=False, device=device)

    def test_training_dropout(self):
        model = eva_vit_model.Attention(12, num_heads=3, xattn=True, attn_drop=0.4).train()
        with patch.object(torch.nn.functional, "scaled_dot_product_attention",
                          wraps=torch.nn.functional.scaled_dot_product_attention) as sdpa:
            model(torch.randn(2, 5, 12))
            self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.4)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_bfloat16_vision(self):
        # BF16 and the 577-token, 16-head EVA vision shape from issue #54.
        # Check BF16 support independently because older macOS versions lack it.
        try:
            torch.ones(1, device="mps", dtype=torch.bfloat16)
        except (TypeError, RuntimeError):
            self.skipTest("MPS BF16 unavailable")
        model = eva_vit_model.Attention(1024, num_heads=16, xattn=True, subln=True)
        self.check_model(model, (torch.randn(1, 577, 1024),), {},
                         use_sdpa=True, device="mps", dtype=torch.bfloat16)

    def test_model_dispatch_without_xformers(self):
        # EVAVisionTransformer used to disable xattn entirely on missing imports.
        # Also cover ResidualAttentionBlock's dispatch to its own Attention class.
        with patch.object(eva_vit_model, "XFORMERS_IS_AVAILBLE", False), \
             patch.object(transformer, "xops", None), \
             patch.object(torch.nn.functional, "scaled_dot_product_attention",
                          wraps=torch.nn.functional.scaled_dot_product_attention) as sdpa:
            vision = eva_vit_model.EVAVisionTransformer(
                img_size=16, patch_size=8, embed_dim=12, depth=1,
                num_heads=3, num_classes=2, xattn=True,
            ).eval()
            text = transformer.ResidualAttentionBlock(12, 3, xattn=True).eval()
            with torch.no_grad():
                self.assertTrue(vision.blocks[0].attn.xattn)
                self.assertEqual(vision(torch.randn(1, 3, 16, 16)).shape, (1, 2))
                self.assertEqual(text(torch.randn(5, 2, 12)).shape, (5, 2, 12))
                self.assertEqual(sdpa.call_count, 2)

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps(self):
        self.check_device("mps")


if __name__ == "__main__":
    unittest.main()
