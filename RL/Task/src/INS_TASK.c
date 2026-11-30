#include "INS_TASK.h"

#include "spi.h"
#include "tim.h"
#include "BMI088driver.h"
#include "BMI088Middleware.h"
#include "ekf.h"
#include "bsp_dwt.h"

#include "FreeRTOS.h"
#include "task.h"

#define INS_NOTIFY_TRIGGER (1UL << 0) /* PA0(EXTI0) 唤醒任务 */

#define ACCEL_DMA_LEN      9U
#define GYRO_DMA_LEN       8U
#define TEMP_DMA_LEN       4U

/* BMI088 SPI 读寄存器时前面有 1~2 个 dummy 字节 */
#define ACCEL_DATA_OFFSET  2U
#define GYRO_DATA_OFFSET   1U
#define TEMP_DATA_OFFSET   2U

/* ==========================================================================
 * 上电静止陀螺零偏标定（迁移自同目录 rl 工程，实测效果已验证）
 * ==========================================================================
 * 六面校准（BMI088driver.c 的 BMI088_GYRO_BIAS）给的是标定那一刻的常量零偏，
 * 覆盖不了温漂和个体差异，残余仍在 0.001 rad/s 量级（≈3.4 °/min）。
 * yaw 完全由 z 轴陀螺积分、没有绝对参考，加速度计纠正不了它 —— 这点残余
 * 就是"静止放着也会飘"的全部根源。
 *
 * 所以恒温到位后、开 DMA 和中断之前，再静止采 2 s 测一次三轴残余零偏，
 * 运行时逐帧从 BMI088.gyro[] 中扣除（做法与 gimbal 工程一致）。
 * ========================================================================== */
#define GYRO_BIAS_CALIB_SAMPLES     2000U /* 2 s：1 kHz tick × osDelay(1) */
#define GYRO_BIAS_CALIB_ATTEMPTS    3U    /* 窗口内车被碰到就整窗重测，最多 3 次 */
#define GYRO_BIAS_CALIB_VALID_MIN   1500U /* 单窗至少要这么多"静止"样本（75%） */
#define GYRO_BIAS_CALIB_STILL_LIMIT 0.05f /* 单帧三轴合成角速度上限 rad/s（≈2.9 °/s） */

/* 标定结果（rad/s），运行时逐帧扣除；对外声明见 INS_TASK.h */
float ins_gyro_bias_runtime[3] = {0.0f, 0.0f, 0.0f};
uint8_t ins_gyro_bias_calib_ok = 0U;

/* EKF 首次完整解算就绪标志：0 = 未就绪（chassis_task 停在等待循环里），
 * 1 = 已放行。只在 ekf_update() 第一次返回 EKF_OK 时由 0 变 1，之后不再回零。
 * 对外声明见 INS_TASK.h。 */
volatile uint8_t ins_ready_flag = 0U;

typedef enum
{
    INS_DMA_IDLE = 0,
    INS_DMA_ACCEL,
    INS_DMA_GYRO,
    INS_DMA_TEMP
} ins_dma_stage_t;

static TaskHandle_t ins_task_handle = NULL;
static volatile ins_dma_stage_t ins_dma_stage = INS_DMA_IDLE;
static volatile uint8_t imu_start_dma_flag = 0U;

/* 来自 BMI088 INT 引脚的读请求 */
static volatile uint8_t accel_dr_flag = 0U;
static volatile uint8_t gyro_dr_flag = 0U;
static volatile uint8_t temp_dr_flag = 0U;

/* DMA 已完成、等待任务解析的数据 */
static volatile uint8_t accel_ready = 0U;
static volatile uint8_t gyro_ready = 0U;
static volatile uint8_t temp_ready = 0U;

/* accel + gyro 都到齐，任务可以解算姿态 */
static volatile uint8_t imu_data_ready = 0U;

/* ---- SPI2 DMA 收发缓冲 ----
 * DMA1 访问不到 DTCM(0x20000000)，所以这些缓冲必须显式放进 .dma_buffer 段
 * （链接脚本把它固定在 AXI SRAM / RAM_D1，DMA 可达）。
 * 该段是 NOLOAD：不占 FLASH、上电内容不确定，因此**不能带编译期初值**，
 * 三个 TX 命令缓冲由 ins_imu_dma_buf_init() 在启用 DMA 之前写入。 */
#define INS_DMA_BUF __attribute__((section(".dma_buffer"), aligned(32)))

static uint8_t accel_dma_tx_buf[ACCEL_DMA_LEN] INS_DMA_BUF;
static uint8_t gyro_dma_tx_buf[GYRO_DMA_LEN] INS_DMA_BUF;
static uint8_t temp_dma_tx_buf[TEMP_DMA_LEN] INS_DMA_BUF;

static uint8_t accel_dma_rx_buf[ACCEL_DMA_LEN] INS_DMA_BUF;
static uint8_t gyro_dma_rx_buf[GYRO_DMA_LEN] INS_DMA_BUF;
static uint8_t temp_dma_rx_buf[TEMP_DMA_LEN] INS_DMA_BUF;

/*
 * 写入三个 SPI 读命令缓冲（NOLOAD 段没有初值，必须运行期写）。
 * 命令格式：首字节 = 寄存器地址 | 0x80（读位），其余字节 0xFF 作 dummy；
 * SPI 是 TransmitReceive，收发的数据走同一位置，dummy 会被覆盖成读回的数据。
 */
static void ins_imu_dma_buf_init(void)
{
    uint8_t i;

    for (i = 0U; i < GYRO_DMA_LEN; i++)
    {
        gyro_dma_tx_buf[i] = 0xFFU;
    }
    for (i = 0U; i < ACCEL_DMA_LEN; i++)
    {
        accel_dma_tx_buf[i] = 0xFFU;
    }
    for (i = 0U; i < TEMP_DMA_LEN; i++)
    {
        temp_dma_tx_buf[i] = 0xFFU;
    }

    gyro_dma_tx_buf[0] = 0x82U;   /* GYRO_X_L，连续读 6 字节 */
    accel_dma_tx_buf[0] = 0x92U;  /* ACCEL_X_L，读 6 字节 + 温度 2 字节 */
    temp_dma_tx_buf[0] = 0xA2U;   /* TEMP，读 2 字节 */
}

/*
 * 根据 INT 引脚产生的请求启动下一路 SPI DMA。
 * 同一个传感器上一次的数据还没被任务取走时（ready=1），不覆盖它的接收缓冲。
 */
static void ins_imu_cmd_dma(void)
{
    if ((imu_start_dma_flag == 0U) || (ins_dma_stage != INS_DMA_IDLE))
    {
        return;
    }

    /* 陀螺仪优先 */
    if ((gyro_dr_flag != 0U) && (gyro_ready == 0U))
    {
        gyro_dr_flag = 0U;
        ins_dma_stage = INS_DMA_GYRO;
        BMI088_GYRO_NS_L();
        if (HAL_SPI_TransmitReceive_DMA(&hspi2, gyro_dma_tx_buf, gyro_dma_rx_buf,
                                        GYRO_DMA_LEN) != HAL_OK)
        {
            BMI088_GYRO_NS_H();
            ins_dma_stage = INS_DMA_IDLE;
            gyro_dr_flag = 1U;
        }
        return;
    }

    /* 加速度计 */
    if ((accel_dr_flag != 0U) && (accel_ready == 0U))
    {
        accel_dr_flag = 0U;
        ins_dma_stage = INS_DMA_ACCEL;
        BMI088_ACCEL_NS_L();
        if (HAL_SPI_TransmitReceive_DMA(&hspi2, accel_dma_tx_buf, accel_dma_rx_buf,
                                        ACCEL_DMA_LEN) != HAL_OK)
        {
            BMI088_ACCEL_NS_H();
            ins_dma_stage = INS_DMA_IDLE;
            accel_dr_flag = 1U;
        }
        return;
    }

    /* 温度接在加速度计 CS 上；优先级最低 */
    if ((temp_dr_flag != 0U) && (temp_ready == 0U))
    {
        temp_dr_flag = 0U;
        ins_dma_stage = INS_DMA_TEMP;
        BMI088_ACCEL_NS_L();
        if (HAL_SPI_TransmitReceive_DMA(&hspi2, temp_dma_tx_buf, temp_dma_rx_buf,
                                        TEMP_DMA_LEN) != HAL_OK)
        {
            BMI088_ACCEL_NS_H();
            ins_dma_stage = INS_DMA_IDLE;
            temp_dr_flag = 1U;
        }
        return;
    }
}

/* PA0 -> EXTI0：只负责唤醒 INS 任务 */
void EXTI0_IRQHandler(void)
{
    HAL_GPIO_EXTI_IRQHandler(GPIO_PIN_0);
}

void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin)
{
    if (GPIO_Pin == ACC_INT_Pin)
    {
        /* 加速度计数据就绪：请求 accel + temp 两路 DMA */
        accel_dr_flag = 1U;
        temp_dr_flag = 1U;
        ins_imu_cmd_dma();
    }
    else if (GPIO_Pin == GYRO_INT_Pin)
    {
        /* 陀螺仪数据就绪：请求 gyro DMA */
        gyro_dr_flag = 1U;
        ins_imu_cmd_dma();
    }
    else if (GPIO_Pin == GPIO_PIN_0)
    {
        BaseType_t xHigherPriorityTaskWoken = pdFALSE;
        if (ins_task_handle != NULL)
        {
            (void)xTaskNotifyFromISR(ins_task_handle, INS_NOTIFY_TRIGGER,
                                     eSetBits, &xHigherPriorityTaskWoken);
            portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
        }
    }
}

/* SPI2 DMA 完成：释放 CS、标记数据 ready、接着启动下一路请求 */
void HAL_SPI_TxRxCpltCallback(SPI_HandleTypeDef *hspi)
{
    if (hspi->Instance != SPI2)
    {
        return;
    }

    switch (ins_dma_stage)
    {
    case INS_DMA_ACCEL:
        BMI088_ACCEL_NS_H();
        accel_ready = 1U;
        ins_dma_stage = INS_DMA_IDLE;
        ins_imu_cmd_dma();
        break;

    case INS_DMA_GYRO:
        BMI088_GYRO_NS_H();
        gyro_ready = 1U;
        ins_dma_stage = INS_DMA_IDLE;
        ins_imu_cmd_dma();
        break;

    case INS_DMA_TEMP:
        BMI088_ACCEL_NS_H();
        temp_ready = 1U;
        ins_dma_stage = INS_DMA_IDLE;
        ins_imu_cmd_dma();
        break;

    default:
        break;
    }

    /* 加速度和陀螺仪都到齐后，用 PA0 软件 EXTI 唤醒任务 */
    if ((accel_ready != 0U) && (gyro_ready != 0U) && (imu_data_ready == 0U))
    {
        imu_data_ready = 1U;
        __HAL_GPIO_EXTI_GENERATE_SWIT(GPIO_PIN_0);
    }
}

void HAL_SPI_ErrorCallback(SPI_HandleTypeDef *hspi)
{
    if (hspi->Instance == SPI2)
    {
        if ((ins_dma_stage == INS_DMA_ACCEL) || (ins_dma_stage == INS_DMA_TEMP))
        {
            BMI088_ACCEL_NS_H();
        }
        else if (ins_dma_stage == INS_DMA_GYRO)
        {
            BMI088_GYRO_NS_H();
        }
        ins_dma_stage = INS_DMA_IDLE;
    }
}

/*
 * 上电静止零偏标定：在一个静止窗口内累加陀螺三轴输出，均值即残余零偏。
 *
 * 单帧三轴合成角速度超过 GYRO_BIAS_CALIB_STILL_LIMIT 的样本视为"有人在动车"，
 * 直接丢弃；有效样本不足 GYRO_BIAS_CALIB_VALID_MIN 则判定本窗无效、整窗重测。
 * 宁可不标定也不能把一次碰撞的均值当成零偏烧进去 —— 错的零偏比不补偿更糟，
 * 因为它会变成此后每一帧 yaw 的系统性漂移。
 *
 * @return 1 = 标定成功且已启用补偿；0 = 失败，ins_gyro_bias_runtime 保持全 0。
 */
static uint8_t ins_gyro_bias_calibrate(void)
{
    uint8_t attempt;
    uint32_t i;

    ins_gyro_bias_calib_ok = 0U;
    ins_gyro_bias_runtime[0] = 0.0f;
    ins_gyro_bias_runtime[1] = 0.0f;
    ins_gyro_bias_runtime[2] = 0.0f;

    for (attempt = 0U; attempt < GYRO_BIAS_CALIB_ATTEMPTS; attempt++)
    {
        float sum[3] = {0.0f, 0.0f, 0.0f};
        uint32_t valid = 0U;

        for (i = 0U; i < GYRO_BIAS_CALIB_SAMPLES; i++)
        {
            float gyro_norm2;

            BMI088_read(&BMI088);
            /* 标定期间保持加热：温度一变零偏就变，测出来就不准了 */
            IMU_Temperature_Control(BMI088.temperature);

            gyro_norm2 = SQUARE(BMI088.gyro[0])
                       + SQUARE(BMI088.gyro[1])
                       + SQUARE(BMI088.gyro[2]);
            if (gyro_norm2 < SQUARE(GYRO_BIAS_CALIB_STILL_LIMIT))
            {
                sum[0] += BMI088.gyro[0];
                sum[1] += BMI088.gyro[1];
                sum[2] += BMI088.gyro[2];
                valid++;
            }

            osDelay(1U);
        }

        if (valid >= GYRO_BIAS_CALIB_VALID_MIN)
        {
            ins_gyro_bias_runtime[0] = sum[0] / (float)valid;
            ins_gyro_bias_runtime[1] = sum[1] / (float)valid;
            ins_gyro_bias_runtime[2] = sum[2] / (float)valid;
            ins_gyro_bias_calib_ok = 1U;
            break;
        }
    }

    /* 标定期间一直在加热，结束时关掉，交回运行时的温控 */
    TIM3->CCR4 = 0U;

    return ins_gyro_bias_calib_ok;
}

void ins_task(void *argument)
{
    (void)argument;

    ins_task_handle = xTaskGetCurrentTaskHandle();

    /* 初始化 DWT 计时、BMI088 寄存器、加热 PWM */
    DWT_Init(SystemCoreClock / 1000000U);
    (void)BMI088_init();
    (void)HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_4);

    /*
     * 恒温预热：在达到 target_temp 之前不初始化 EKF、不启动姿态解算。
     * 用 osDelay(10) 让出 CPU，CAN/REMOTE 等低优先级任务仍然可以运行。
     */
    while (BMI088.temperature < target_temp)
    {
        BMI088_read(&BMI088);
        if (BMI088.temperature < target_temp)
        {
            IMU_Temperature_Control(BMI088.temperature);
        }
        osDelay(10U);
    }
    TIM3->CCR4 = 0U;

    /* 恒温到位后做上电静止零偏标定。此刻还没开 DMA、没使能 EXTI0，
     * BMI088_read() 走的阻塞 SPI 时序与刚才的预热循环完全一致；
     * 标定结束后再初始化 EKF，保证第一帧 yaw 就是零偏已扣除的。 */
    (void)ins_gyro_bias_calibrate();

    /* 温度到位后再初始化 EKF 和中断触发 */
    ekf_init(&EKF);

    /* 使能 PA0 的 EXTI0：任务只被 PA0 唤醒 */
    HAL_NVIC_SetPriority(EXTI0_IRQn, 6, 0);
    HAL_NVIC_EnableIRQ(EXTI0_IRQn);

    /* 填好 SPI 读命令缓冲（NOLOAD 段没有初值），必须在启用 DMA 之前完成 */
    ins_imu_dma_buf_init();

    /* 允许 INT 引脚触发 SPI DMA，并处理初始化期间可能已经挂起的请求 */
    imu_start_dma_flag = 1U;
    ins_imu_cmd_dma();

    uint32_t notify_bits = 0U;

    while (1)
    {
        (void)xTaskNotifyWait(0U, 0xFFFFFFFFU, &notify_bits, portMAX_DELAY);

        if ((notify_bits & INS_NOTIFY_TRIGGER) != 0U)
        {
            uint8_t do_accel = 0U;
            uint8_t do_gyro = 0U;
            uint8_t do_temp = 0U;

            /* 先原子地取走 ready 标志，避免解析过程中新数据覆盖 */
            taskENTER_CRITICAL();
            if (imu_data_ready != 0U)
            {
                imu_data_ready = 0U;

                do_accel = accel_ready;
                accel_ready = 0U;
                do_gyro = gyro_ready;
                gyro_ready = 0U;
                do_temp = temp_ready;
                temp_ready = 0U;
            }
            taskEXIT_CRITICAL();

            if ((do_accel != 0U) || (do_gyro != 0U) || (do_temp != 0U))
            {
                if (do_accel != 0U)
                {
                    BMI088_accel_read_over(accel_dma_rx_buf + ACCEL_DATA_OFFSET, &BMI088);
                }
                if (do_gyro != 0U)
                {
                    BMI088_gyro_read_over(gyro_dma_rx_buf + GYRO_DATA_OFFSET, &BMI088);
                }
                if (do_temp != 0U)
                {
                    BMI088_temperature_read_over(temp_dma_rx_buf + TEMP_DATA_OFFSET, &BMI088);
                }

                /* 扣除上电静止标定得到的残余零偏（含 z 轴）。
                 * 必须在 ekf_update() 之前做：yaw 由 z 轴陀螺积分，
                 * 这里少扣的每一个 rad/s 都会变成 yaw 的持续漂移。
                 * 标定失败时该数组全 0，本段等价于空操作。 */
                BMI088.gyro[0] -= ins_gyro_bias_runtime[0];
                BMI088.gyro[1] -= ins_gyro_bias_runtime[1];
                BMI088.gyro[2] -= ins_gyro_bias_runtime[2];

                /* 姿态解算 + 温度控制 */
                IMU_Temperature_Control(BMI088.temperature);
                (void)ekf_update(&EKF, &BMI088);

                /* 放行 chassis_task：ekf_update() 的每条失败分支都在换算欧拉角
                 * 之前 return，所以只有 EKF.status == EKF_OK 的这一帧，
                 * pitch_rad / gyro / accel 才是本帧的新值。判在调用之后而不是
                 * 之前，是因为 ekf_init() 会把 status 预置成 EKF_OK（它表示
                 * "可以开始滤波"，不代表"已经算过"）。
                 * 置位后不再回零：进闭环之后个别帧被门限拒绝（EKF_REJECTED）
                 * 时 EKF 内部仍保留上一次有效姿态，底盘不该被踢回等待。 */
                if ((ins_ready_flag == 0U) && (EKF.status == EKF_OK))
                {
                    ins_ready_flag = 1U;
                }

                /* 解析完缓冲区后，把积压的 INT 请求继续发出去 */
                ins_imu_cmd_dma();
            }
        }
    }
}
