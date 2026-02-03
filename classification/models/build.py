from .intern_image import InternImage
from .intern_image_meta_former import InternImageMetaFormer
import torch

def build_model(config):
    model_type = config.MODEL.TYPE
    if model_type == 'intern_image':
        model = InternImage(
            core_op=config.MODEL.INTERN_IMAGE.CORE_OP,
            num_classes=config.MODEL.NUM_CLASSES,
            channels=config.MODEL.INTERN_IMAGE.CHANNELS,
            depths=config.MODEL.INTERN_IMAGE.DEPTHS,
            groups=config.MODEL.INTERN_IMAGE.GROUPS,
            layer_scale=config.MODEL.INTERN_IMAGE.LAYER_SCALE,
            offset_scale=config.MODEL.INTERN_IMAGE.OFFSET_SCALE,
            post_norm=config.MODEL.INTERN_IMAGE.POST_NORM,
            mlp_ratio=config.MODEL.INTERN_IMAGE.MLP_RATIO,
            with_cp=config.TRAIN.USE_CHECKPOINT,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            res_post_norm=config.MODEL.INTERN_IMAGE.RES_POST_NORM,
            dw_kernel_size=config.MODEL.INTERN_IMAGE.DW_KERNEL_SIZE,
            use_clip_projector=config.MODEL.INTERN_IMAGE.USE_CLIP_PROJECTOR,
            level2_post_norm=config.MODEL.INTERN_IMAGE.LEVEL2_POST_NORM,
            level2_post_norm_block_ids=config.MODEL.INTERN_IMAGE.LEVEL2_POST_NORM_BLOCK_IDS,
            center_feature_scale=config.MODEL.INTERN_IMAGE.CENTER_FEATURE_SCALE,
            remove_center=config.MODEL.INTERN_IMAGE.REMOVE_CENTER,
        )
    elif model_type == 'intern_image_meta_former':
        model = InternImageMetaFormer(
            core_op=config.MODEL.INTERN_IMAGE.CORE_OP,
            num_classes=config.MODEL.NUM_CLASSES,
            channels=config.MODEL.INTERN_IMAGE.CHANNELS,
            depths=config.MODEL.INTERN_IMAGE.DEPTHS,
            groups=config.MODEL.INTERN_IMAGE.GROUPS,
            layer_scale=config.MODEL.INTERN_IMAGE.LAYER_SCALE,
            offset_scale=config.MODEL.INTERN_IMAGE.OFFSET_SCALE,
            post_norm=config.MODEL.INTERN_IMAGE.POST_NORM,
            mlp_ratio=config.MODEL.INTERN_IMAGE.MLP_RATIO,
            with_cp=config.TRAIN.USE_CHECKPOINT,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            res_post_norm=config.MODEL.INTERN_IMAGE.RES_POST_NORM,
            dw_kernel_size=config.MODEL.INTERN_IMAGE.DW_KERNEL_SIZE,
            use_clip_projector=config.MODEL.INTERN_IMAGE.USE_CLIP_PROJECTOR,
            level2_post_norm=config.MODEL.INTERN_IMAGE.LEVEL2_POST_NORM,
            level2_post_norm_block_ids=config.MODEL.INTERN_IMAGE.LEVEL2_POST_NORM_BLOCK_IDS,
            center_feature_scale=config.MODEL.INTERN_IMAGE.CENTER_FEATURE_SCALE,
            remove_center=config.MODEL.INTERN_IMAGE.REMOVE_CENTER,
        )
    else:
        raise NotImplementedError(f'Unknown model: {model_type}')

    # --- Add this block to load pretrained and reinit head ---
    if config.MODEL.PRETRAINED:
        ckpt = torch.load(config.MODEL.PRETRAINED, map_location='cpu')
        state = ckpt.get('state_dict', ckpt)
        # remove keys related to classifier head
        head_keys = [k for k in state.keys() if 'head' in k or 'fc' in k or 'classifier' in k]
        for k in head_keys:
            del state[k]
        model.load_state_dict(state, strict=False)

        # Now reinitialize the head to output 14 classes (or config.MODEL.NUM_CLASSES)
        num_features = model.head.in_features  # or check correct attribute
        model.head = torch.nn.Linear(num_features, config.MODEL.NUM_CLASSES)

        # Init head weights & bias
        torch.nn.init.xavier_uniform_(model.head.weight)
        if model.head.bias is not None:
            torch.nn.init.constant_(model.head.bias, 0.0)

    return model
