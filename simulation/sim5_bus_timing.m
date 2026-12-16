%% sim5_bus_timing.m  --  I2C 시간예산, ADC 스트림, 직렬 처리량, 타임스탬프 지터
clear; clc; close all; rng(3);
fI2C = 400e3;  tbyte = 9/fI2C;                     % 바이트당 9 클럭(8bit+ACK)
tx = @(nw,nr) (1+nw)*tbyte + (nw>0 && nr>0)*tbyte + (nr>0)*(1+nr)*tbyte;  % addr+write bytes (+restart addr)+read
t_mpu = tx(1,14);   t_fdc = tx(1,2)+tx(2,0)*0;
Ttot  = 2*t_mpu + t_fdc;      % 열전대는 I2C가 아니라 SPI(별도)
fprintf('I2C %.0f kHz: MPU(14B)=%.3f ms x2, FDC1004(결과 2B)=%.3f ms -> 1사이클 %.3f ms (최대 %.0f Hz)\n', ...
    fI2C/1e3, t_mpu*1e3, t_fdc*1e3, Ttot*1e3, 1/Ttot);
fprintf('MPU-6050 가속도 출력률 1 kHz(DLPF 사용 시), 대역폭 최대 260 Hz(DLPF_CFG=0). 열전대 IC(MAX6675/31855) 최대 약 5~10 Hz, SPI 32bit 읽기(~10 us)는 무시 가능. FDC1004 최대 400 S/s.\n');

%% 권장: 2-스트림
fs_adc = 4000;                                      % 피에조+FSR 타이머 ISR 샘플링 [S/s/ch]
fs_i2c = 500;                                       % IMU x2 + FDC (+열전대 SPI) 루프 [Hz]
bytes_adc = fs_adc*(4+2+2);                          % t_us(u32)+piezo(u16)+fsr(u16)  [B/s]
bytes_i2c = fs_i2c*(4+2*6+2+2+4);                    % t + 2xIMU(3x int16) + tc(int16) + cap(int32)
fprintf('스트림 A(ADC): %d B/s,  스트림 B(I2C): %d B/s,  합계 %.1f kB/s\n', bytes_adc, bytes_i2c, (bytes_adc+bytes_i2c)/1e3);
fprintf('115200 baud 한계 ≈ %.1f kB/s -> 불가, USB CDC(네이티브 USB) 사용\n', 115200/10/1e3);
fprintf('같은 데이터를 CSV 텍스트(~60 B/행)로 보내면 %.0f kB/s\n', fs_i2c*60/1e3 + fs_adc*20/1e3);

%% 타임스탬프 지터 -> 스트림 병합 오차
N = 5000; Ts = 1/fs_i2c;
jit = 50e-6*randn(N,1) + 100e-6*(rand(N,1)<0.01).*rand(N,1);   % 평상 50us rms + 가끔 USB/ISR 지연(가정)
tstamp = (0:N-1)'*Ts + jit;
dts = diff(tstamp);
fprintf('샘플 간격: 평균 %.3f ms, std %.1f us, 최대 %.3f ms\n', 1e3*mean(dts), 1e6*std(dts), 1e3*max(dts));
fprintf('규원 팀 로그(관절)와 병합 시 필요 동기: 공통 시작 이벤트(예: 접촉 순간 FSR 급상승)로 오프셋 보정\n');
figure; histogram(dts*1e3, 60); grid on; xlabel('dt [ms]'); title('loop interval jitter (가정)');
