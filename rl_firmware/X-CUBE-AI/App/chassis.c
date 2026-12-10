/**
  ******************************************************************************
  * @file    chassis.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-12-10T12:00:04+0800
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "chassis.h"
#include "chassis_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_chassis
 
#undef AI_CHASSIS_MODEL_SIGNATURE
#define AI_CHASSIS_MODEL_SIGNATURE     "0x720eb649dbbef581f9037fe04335d230"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2026-12-10T12:00:04+0800"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_CHASSIS_N_BATCHES
#define AI_CHASSIS_N_BATCHES         (1)

static ai_ptr g_chassis_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_chassis_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  obs_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 25, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  sub_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 25, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  div_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 25, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  linear_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  val_5_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  linear_1_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  val_9_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  linear_2_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 64, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  val_13_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 64, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  actions_output_array, AI_ARRAY_FORMAT_FLOAT|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 6, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  add_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 25, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  mean_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 25, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  linear_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 3200, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  linear_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  linear_1_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 16384, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  linear_1_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 128, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  linear_2_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 8192, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  linear_2_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 64, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  actions_weights_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 384, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  actions_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 6, AI_STATIC)

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  actions_bias, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 6, 1, 1), AI_STRIDE_INIT(4, 4, 4, 24, 24),
  1, &actions_bias_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  actions_output, AI_STATIC,
  1, 0x0,
  AI_SHAPE_INIT(4, 1, 6, 1, 1), AI_STRIDE_INIT(4, 4, 4, 24, 24),
  1, &actions_output_array, NULL)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  actions_weights, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 64, 6, 1, 1), AI_STRIDE_INIT(4, 4, 256, 1536, 1536),
  1, &actions_weights_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  add, AI_STATIC,
  3, 0x0,
  AI_SHAPE_INIT(4, 1, 25, 1, 1), AI_STRIDE_INIT(4, 4, 4, 100, 100),
  1, &add_array, NULL)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  div_output, AI_STATIC,
  4, 0x0,
  AI_SHAPE_INIT(4, 1, 25, 1, 1), AI_STRIDE_INIT(4, 4, 4, 100, 100),
  1, &div_output_array, NULL)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  linear_1_bias, AI_STATIC,
  5, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &linear_1_bias_array, NULL)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  linear_1_output, AI_STATIC,
  6, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &linear_1_output_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  linear_1_weights, AI_STATIC,
  7, 0x0,
  AI_SHAPE_INIT(4, 128, 128, 1, 1), AI_STRIDE_INIT(4, 4, 512, 65536, 65536),
  1, &linear_1_weights_array, NULL)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  linear_2_bias, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &linear_2_bias_array, NULL)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  linear_2_output, AI_STATIC,
  9, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &linear_2_output_array, NULL)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  linear_2_weights, AI_STATIC,
  10, 0x0,
  AI_SHAPE_INIT(4, 128, 64, 1, 1), AI_STRIDE_INIT(4, 4, 512, 32768, 32768),
  1, &linear_2_weights_array, NULL)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  linear_bias, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &linear_bias_array, NULL)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  linear_output, AI_STATIC,
  12, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &linear_output_array, NULL)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  linear_weights, AI_STATIC,
  13, 0x0,
  AI_SHAPE_INIT(4, 25, 128, 1, 1), AI_STRIDE_INIT(4, 4, 100, 12800, 12800),
  1, &linear_weights_array, NULL)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  mean, AI_STATIC,
  14, 0x0,
  AI_SHAPE_INIT(4, 1, 25, 1, 1), AI_STRIDE_INIT(4, 4, 4, 100, 100),
  1, &mean_array, NULL)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  obs_output, AI_STATIC,
  15, 0x0,
  AI_SHAPE_INIT(4, 1, 25, 1, 1), AI_STRIDE_INIT(4, 4, 4, 100, 100),
  1, &obs_output_array, NULL)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  sub_output, AI_STATIC,
  16, 0x0,
  AI_SHAPE_INIT(4, 1, 25, 1, 1), AI_STRIDE_INIT(4, 4, 4, 100, 100),
  1, &sub_output_array, NULL)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  val_13_output, AI_STATIC,
  17, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &val_13_output_array, NULL)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  val_5_output, AI_STATIC,
  18, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &val_5_output_array, NULL)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  val_9_output, AI_STATIC,
  19, 0x0,
  AI_SHAPE_INIT(4, 1, 128, 1, 1), AI_STRIDE_INIT(4, 4, 4, 512, 512),
  1, &val_9_output_array, NULL)



/**  Layer declarations section  **********************************************/


AI_TENSOR_CHAIN_OBJ_DECLARE(
  actions_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_13_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &actions_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &actions_weights, &actions_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  actions_layer, 9,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &actions_chain,
  NULL, &actions_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float val_13_nl_params_data[] = { 1.0 };
AI_ARRAY_OBJ_DECLARE(
    val_13_nl_params, AI_ARRAY_FORMAT_FLOAT,
    val_13_nl_params_data, val_13_nl_params_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  val_13_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_2_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_13_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  val_13_layer, 8,
  NL_TYPE, 0x0, NULL,
  nl, forward_elu,
  &val_13_chain,
  NULL, &actions_layer, AI_STATIC, 
  .nl_params = &val_13_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  linear_2_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_2_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &linear_2_weights, &linear_2_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  linear_2_layer, 7,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &linear_2_chain,
  NULL, &val_13_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float val_9_nl_params_data[] = { 1.0 };
AI_ARRAY_OBJ_DECLARE(
    val_9_nl_params, AI_ARRAY_FORMAT_FLOAT,
    val_9_nl_params_data, val_9_nl_params_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  val_9_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_9_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  val_9_layer, 6,
  NL_TYPE, 0x0, NULL,
  nl, forward_elu,
  &val_9_chain,
  NULL, &linear_2_layer, AI_STATIC, 
  .nl_params = &val_9_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  linear_1_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &linear_1_weights, &linear_1_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  linear_1_layer, 5,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &linear_1_chain,
  NULL, &val_9_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float val_5_nl_params_data[] = { 1.0 };
AI_ARRAY_OBJ_DECLARE(
    val_5_nl_params, AI_ARRAY_FORMAT_FLOAT,
    val_5_nl_params_data, val_5_nl_params_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  val_5_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &val_5_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  val_5_layer, 4,
  NL_TYPE, 0x0, NULL,
  nl, forward_elu,
  &val_5_chain,
  NULL, &linear_1_layer, AI_STATIC, 
  .nl_params = &val_5_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  linear_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &div_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &linear_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &linear_weights, &linear_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  linear_layer, 3,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense,
  &linear_chain,
  NULL, &val_5_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  div_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &sub_output, &add),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &div_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  div_layer, 2,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &div_chain,
  NULL, &linear_layer, AI_STATIC, 
  .operation = ai_div_f32, 
  .buffer_operation = ai_div_buffer_f32, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  sub_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &obs_output, &mean),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &sub_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  sub_layer, 1,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &sub_chain,
  NULL, &div_layer, AI_STATIC, 
  .operation = ai_sub_f32, 
  .buffer_operation = ai_sub_buffer_f32, 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 114144, 1, 1),
    114144, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 1024, 1, 1),
    1024, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_CHASSIS_IN_NUM, &obs_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_CHASSIS_OUT_NUM, &actions_output),
  &sub_layer, 0x6b7dfb67, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 114144, 1, 1),
      114144, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 1024, 1, 1),
      1024, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_CHASSIS_IN_NUM, &obs_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_CHASSIS_OUT_NUM, &actions_output),
  &sub_layer, 0x6b7dfb67, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool chassis_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_chassis_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    obs_output_array.data = AI_PTR(g_chassis_activations_map[0] + 412);
    obs_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 412);
    sub_output_array.data = AI_PTR(g_chassis_activations_map[0] + 412);
    sub_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 412);
    div_output_array.data = AI_PTR(g_chassis_activations_map[0] + 412);
    div_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 412);
    linear_output_array.data = AI_PTR(g_chassis_activations_map[0] + 512);
    linear_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 512);
    val_5_output_array.data = AI_PTR(g_chassis_activations_map[0] + 512);
    val_5_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 512);
    linear_1_output_array.data = AI_PTR(g_chassis_activations_map[0] + 0);
    linear_1_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 0);
    val_9_output_array.data = AI_PTR(g_chassis_activations_map[0] + 512);
    val_9_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 512);
    linear_2_output_array.data = AI_PTR(g_chassis_activations_map[0] + 0);
    linear_2_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 0);
    val_13_output_array.data = AI_PTR(g_chassis_activations_map[0] + 256);
    val_13_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 256);
    actions_output_array.data = AI_PTR(g_chassis_activations_map[0] + 0);
    actions_output_array.data_start = AI_PTR(g_chassis_activations_map[0] + 0);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool chassis_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_chassis_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    add_array.format |= AI_FMT_FLAG_CONST;
    add_array.data = AI_PTR(g_chassis_weights_map[0] + 0);
    add_array.data_start = AI_PTR(g_chassis_weights_map[0] + 0);
    mean_array.format |= AI_FMT_FLAG_CONST;
    mean_array.data = AI_PTR(g_chassis_weights_map[0] + 100);
    mean_array.data_start = AI_PTR(g_chassis_weights_map[0] + 100);
    linear_weights_array.format |= AI_FMT_FLAG_CONST;
    linear_weights_array.data = AI_PTR(g_chassis_weights_map[0] + 200);
    linear_weights_array.data_start = AI_PTR(g_chassis_weights_map[0] + 200);
    linear_bias_array.format |= AI_FMT_FLAG_CONST;
    linear_bias_array.data = AI_PTR(g_chassis_weights_map[0] + 13000);
    linear_bias_array.data_start = AI_PTR(g_chassis_weights_map[0] + 13000);
    linear_1_weights_array.format |= AI_FMT_FLAG_CONST;
    linear_1_weights_array.data = AI_PTR(g_chassis_weights_map[0] + 13512);
    linear_1_weights_array.data_start = AI_PTR(g_chassis_weights_map[0] + 13512);
    linear_1_bias_array.format |= AI_FMT_FLAG_CONST;
    linear_1_bias_array.data = AI_PTR(g_chassis_weights_map[0] + 79048);
    linear_1_bias_array.data_start = AI_PTR(g_chassis_weights_map[0] + 79048);
    linear_2_weights_array.format |= AI_FMT_FLAG_CONST;
    linear_2_weights_array.data = AI_PTR(g_chassis_weights_map[0] + 79560);
    linear_2_weights_array.data_start = AI_PTR(g_chassis_weights_map[0] + 79560);
    linear_2_bias_array.format |= AI_FMT_FLAG_CONST;
    linear_2_bias_array.data = AI_PTR(g_chassis_weights_map[0] + 112328);
    linear_2_bias_array.data_start = AI_PTR(g_chassis_weights_map[0] + 112328);
    actions_weights_array.format |= AI_FMT_FLAG_CONST;
    actions_weights_array.data = AI_PTR(g_chassis_weights_map[0] + 112584);
    actions_weights_array.data_start = AI_PTR(g_chassis_weights_map[0] + 112584);
    actions_bias_array.format |= AI_FMT_FLAG_CONST;
    actions_bias_array.data = AI_PTR(g_chassis_weights_map[0] + 114120);
    actions_bias_array.data_start = AI_PTR(g_chassis_weights_map[0] + 114120);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_chassis_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_CHASSIS_MODEL_NAME,
      .model_signature   = AI_CHASSIS_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 32156,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x6b7dfb67,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_chassis_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_CHASSIS_MODEL_NAME,
      .model_signature   = AI_CHASSIS_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 32156,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x6b7dfb67,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_chassis_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_chassis_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_chassis_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_chassis_create(network, AI_CHASSIS_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_chassis_data_params_get(&params) != true) {
    err = ai_chassis_get_error(*network);
    return err;
  }
#if defined(AI_CHASSIS_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_CHASSIS_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_chassis_init(*network, &params) != true) {
    err = ai_chassis_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_chassis_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_chassis_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_chassis_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_chassis_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= chassis_configure_weights(net_ctx, params);
  ok &= chassis_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_chassis_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_chassis_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_CHASSIS_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

