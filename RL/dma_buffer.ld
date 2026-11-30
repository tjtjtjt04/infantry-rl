/* ============================================================================
 * dma_buffer.ld —— 只追加 .dma_buffer 段，官方 STM32H723xG_flash.ld 保持原样
 * ============================================================================
 * 用法（见 CMakeLists.txt）：
 *     -T STM32H723xG_flash.ld -T dma_buffer.ld
 *
 * 为什么需要它：
 *   官方脚本把 .data/.bss 放在 DTCM(0x20000000)，而 DMA1/DMA2/BDMA 都访问不到
 *   DTCM。交给 DMA 的缓冲区（INS_TASK.c 的 SPI2 收发缓冲、remote_control.c 的
 *   串口缓冲）用 __attribute__((section(".dma_buffer"))) 声明，必须固定放到
 *   RAM_D1(AXI SRAM, 0x24000000) 才对 DMA 可见。
 *
 * 为什么用 NOLOAD：
 *   不占 FLASH、不进 ELF 的 LOAD 段，烧录 / 校验工具不会去碰 RAM 地址；
 *   这些缓冲区在上电后由代码自己初始化，不需要初值。
 *
 * 护栏：CMakeLists.txt 里加了 --require-defined=__dma_buffer_start/end，
 *   一旦这个脚本没被链接进去，会直接报未定义符号，而不是静默把缓冲区丢进
 *   DMA 访问不到的 DTCM（那种情况要上机发现 IMU 全是 0 才查得出来）。
 * ========================================================================== */

/* ----------------------------------------------------------------------------
 * 1024 字节对齐是给 MPU 用的，不能改回 32
 * ----------------------------------------------------------------------------
 * main.c 的 mpu_dma_buffer_config() 会把 [__dma_buffer_start, __dma_buffer_end)
 * 整段配成 non-cacheable：D-Cache 开着的时候，DMA 直接改物理内存而 CPU 读的是
 * cache 里的旧行，SPI2 / 串口的收发缓冲必须绕开 cache 才正确。
 *
 * MPU region 的基址必须按 region 大小对齐，所以这里头尾都 ALIGN(1024)：
 *   1. 起始地址天然满足 1 KB region 的对齐要求；
 *   2. 整段大小固定是 1024 的整数倍，MPU 区域里不会混进别的变量
 *      （.bss 从 __dma_buffer_end 之后继续分配，天然在区域外）。
 * 以后缓冲区总量涨过 1 KB，段会自动变成 2 KB，main.c 里的 region 尺寸跟着
 * 放大（代码按 span 算），这里不用手改。
 * -------------------------------------------------------------------------- */
SECTIONS
{
  .dma_buffer (NOLOAD) :
  {
    . = ALIGN(1024);
    __dma_buffer_start = .;
    *(.dma_buffer)
    *(.dma_buffer*)
    . = ALIGN(1024);
    __dma_buffer_end = .;
  } >RAM_D1
}
