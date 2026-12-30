#!/usr/bin/env bash
export model_item=MambaVision_T2
export model_type=dynamicTostatic
export batch_size=24
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
