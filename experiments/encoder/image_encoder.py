"""Offline frozen frame features shared by the two raw visual datasets."""

from study import *


def checked(group):
    from fetch import check as ck

    for row in read(Q / "files.json") + read(Q / "extra_inputs.json"):
        if row["group"] == group:
            dest = IN / group / Path(row["path"]).name
            assert ck(dest, row), dest


def dino():
    from transformers import AutoModel, AutoImageProcessor
    import torch

    checked("dino")
    path = IN / "dino"
    p = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    m, info = AutoModel.from_pretrained(
        path,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
        use_safetensors=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    m.requires_grad_(False).eval().cuda()
    assert m.config.hidden_size == 384

    @torch.inference_mode()
    def forward(images):
        q = p(images=images, return_tensors="pt")["pixel_values"]
        assert tuple(q.shape[1:]) == (3, 224, 224)
        return m(pixel_values=q.cuda()).last_hidden_state[:, 0].cpu().numpy()

    return forward
