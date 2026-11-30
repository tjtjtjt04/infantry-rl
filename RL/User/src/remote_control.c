#include "remote_control.h"
#include "common_function.h"
#include "usart.h"

#include <string.h>

#define SBUS_HEAD 0x0F
#define SBUS_END  0x00

/* 乒乓双缓冲：sbus_dma_idx 指向 DMA 正在写的那一块，
 * 另一块可以安全解包，不会和 DMA 抢同一块内存。
 * 必须放 .dma_buffer 段：DMA2 访问不到 DTCM(0x20000000)，链接脚本把该段
 * 固定在 AXI SRAM(RAM_D1)。该段是 NOLOAD，但这里只做接收，无需初值。 */
uint8_t sbus_buf[SBUS_BUFFER_COUNT][SBUS_FRAME_SIZE]
    __attribute__((section(".dma_buffer"), aligned(32)));
volatile uint8_t sbus_dma_idx = 0U;
remoter_t remoter;

/**
 * @brief 单路原始值 -> 归一化整数（-1 / 0 / +1）
 *
 * 整数除法：norm = (raw - 1024) / 783，向 0 截断；
 * 结果只可能是 -1、0、+1，保留符号/方向信息，不使用浮点。
 * 最后再限幅一次，防止异常原始值（>2047 等）越界。
 */
static int16_t remote_rc_normalize_channel(int16_t raw)
{
    int32_t norm = ((int32_t)raw - (int32_t)RC_CH_RAW_CENTER) / (int32_t)RC_CH_RAW_RANGE;

    norm = CLAMP(norm, -1, 1);

    return (int16_t)norm;
}

/**
 * @brief 把 10 路原始通道值全部归一化成整数，写入 rc.ch_norm[]
 */
static void remote_rc_normalize(remoter_t *remote)
{
    uint8_t i;

    for (i = 0U; i < RC_CHANNEL_COUNT; i++)
    {
        remote->rc.ch_norm[i] = remote_rc_normalize_channel(remote->rc.ch[i]);
    }
}

void sbus_frame_parse(remoter_t *remoter, const uint8_t *buf)
{
    uint8_t i;

    if ((buf[0] != SBUS_HEAD) || (buf[SBUS_FRAME_SIZE - 1U] != SBUS_END)) {
        return;
    }

    if (buf[23] == 0x0CU) {
        remoter->online = 0U;
    } else {
        remoter->online = 1U;
    }

    remoter->rc.ch[0] = ((buf[1] | buf[2] << 8) & 0x07FF);
    remoter->rc.ch[1] = ((buf[2] >> 3 | buf[3] << 5) & 0x07FF);
    remoter->rc.ch[2] = ((buf[3] >> 6 | buf[4] << 2 | buf[5] << 10) & 0x07FF);
    remoter->rc.ch[3] = ((buf[5] >> 1 | buf[6] << 7) & 0x07FF);
    remoter->rc.ch[4] = ((buf[6] >> 4 | buf[7] << 4) & 0x07FF);
    remoter->rc.ch[5] = ((buf[7] >> 7 | buf[8] << 1 | buf[9] << 9) & 0x07FF);
    remoter->rc.ch[6] = ((buf[9] >> 2 | buf[10] << 6) & 0x07FF);
    remoter->rc.ch[7] = ((buf[10] >> 5 | buf[11] << 3) & 0x07FF);
    remoter->rc.ch[8] = ((buf[12] | buf[13] << 8) & 0x07FF);
    remoter->rc.ch[9] = ((buf[13] >> 3 | buf[14] << 5) & 0x07FF);

    /* 原始值 -> 归一化整数（10 路全通道） */
    remote_rc_normalize(remoter);

    /* 遥控失联/failsafe：原始值保留，归一化值置中位 0（上层按“无输入”处理） */
    if (remoter->online == 0U) {
        for (i = 0U; i < RC_CHANNEL_COUNT; i++) {
            remoter->rc.ch_norm[i] = 0;
        }
    }
}

/* UART5 DMA 接收事件回调：空闲（IDLE）、半传输（HT）、传输完成（TC）都会进这里
 *
 * 乒乓双缓冲的判别逻辑：
 *   - HT（只收到一半，25 字节时的 13 字节）是半帧：忽略，既不解包也不打断接收；
 *   - TC 且 Size == 25 才是收满一整帧：先把 DMA 指向另一块，再解包刚收满这块；
 *   - 其余（IDLE 把帧截断，Size < 25）：丢弃这一段，原地重新接收、等下一帧重新对齐。
 */
void HAL_UARTEx_RxEventCallback(UART_HandleTypeDef *huart, uint16_t Size)
{
    uint8_t done;
    uint8_t next;
    HAL_UART_RxEventTypeTypeDef event;

    if (huart->Instance != UART5) {
        return;
    }

    event = HAL_UARTEx_GetRxEventType(huart);

    /* 半帧：收满 13 字节就会到这里，不能解包 */
    if (event == HAL_UART_RXEVENT_HT) {
        return;
    }

    done = sbus_dma_idx;

    if ((event == HAL_UART_RXEVENT_TC) && (Size == SBUS_FRAME_SIZE)) {
        /* 一整帧收齐：DMA 立刻切到另一块，本块在解包期间不会被改写 */
        next = (uint8_t)((done + 1U) % SBUS_BUFFER_COUNT);
        sbus_dma_idx = next;
        (void)HAL_UARTEx_ReceiveToIdle_DMA(&huart5, sbus_buf[next], SBUS_FRAME_SIZE);

        sbus_frame_parse(&remoter, sbus_buf[done]);
    } else {
        /* 帧被空闲截断：丢弃这一段，原地重新接收 */
        (void)HAL_UARTEx_ReceiveToIdle_DMA(&huart5, sbus_buf[done], SBUS_FRAME_SIZE);
    }
}

/* UART5 错误回调：先把接收彻底停掉再清缓冲，避免 memset 和 DMA 抢同一块内存 */
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    uint8_t cur;

    if (huart->Instance != UART5) {
        return;
    }

    cur = sbus_dma_idx;

    /* AbortReceive 不加锁，可直接在中断里调用，且会把 RxState 复位成 READY */
    if (HAL_UART_AbortReceive(&huart5) == HAL_OK) {
        memset(sbus_buf[cur], 0, SBUS_FRAME_SIZE);
    }

    (void)HAL_UARTEx_ReceiveToIdle_DMA(&huart5, sbus_buf[cur], SBUS_FRAME_SIZE);
}

/* 初始化：UART5 用 DMA + 空闲中断接收 SBUS，双缓冲乒乓 */
void remote_control_init(void)
{
    memset(&remoter, 0, sizeof(remoter));
    memset(sbus_buf, 0, sizeof(sbus_buf));
    sbus_dma_idx = 0U;

    (void)HAL_UARTEx_ReceiveToIdle_DMA(&huart5, sbus_buf[sbus_dma_idx], SBUS_FRAME_SIZE);
}
