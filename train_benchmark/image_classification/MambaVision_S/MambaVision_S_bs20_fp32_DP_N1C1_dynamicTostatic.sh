#!/usr/bin/env bash
export model_item=MambaVision_S
export model_type=dynamicTostatic
export batch_size=20
source "$(dirname "${BASH_SOURCE[0]}")/../mambavision_train.inc"
