%% sim2_piezo_chain.m  --  피에조(LDT0계열/SEN0209) 등가회로 + HPF + 안티앨리어싱 + ADC
% 모델: 압전필름 = 전하원 -> 전압원 Vs 와 직렬 Cp(약 480pF, LDT0-028K 데이터시트 Exp.3)
%       부하저항 RL 과 병렬 -> 1차 고역통과 fc = 1/(2*pi*RL*(Cp+Cx))
% 핵심 질문: (a) SEN0209 보드의 RL이 얼마인가?  (b) 흔들기(1~10Hz)/탭/문지르기가 살아남는가?
%            (c) 샘플링 fs 와 RC 필터를 어떻게 잡아야 앨리어싱이 안 생기는가?
clear; clc; close all;
Cp = 480e-12;  Cx = 150e-12;              % Cx: 케이블+입력 기생(가정)
RLlist = [1e6 10e6 100e6];                 % 보드 내장 부하(미확인) 후보 + 버퍼 후 후보
fc = 1./(2*pi*RLlist*(Cp+Cx));
for k=1:numel(RLlist), fprintf('RL=%5.0f MOhm -> fc = %6.1f Hz\n', RLlist(k)/1e6, fc(k)); end

%% 0) SEN0209 모듈 자체의 응답 (DFRobot 회로도 V1.0 기준) -- 필름 직결(P2)과 비교
% 필름 -> [R1 10k 풀업 || R8 100k] 부하 -> C1 1uF/R8 -> U1A 폴로워 -> R9 18k + C3 1uF -> U1B 이득 1+150k/1k
m_R1 = 10e3; m_R8 = 100e3; m_C1 = 1e-6; m_R9 = 18e3; m_C3 = 1e-6; m_G = 1 + 150e3/1e3;
m_Rp = 1/(1/m_R1 + 1/m_R8);                      % 필름이 보는 AC 부하 ≈ 9.1 kOhm
fm = logspace(0, 4.5, 400);  sm = 1j*2*pi*fm;
H1 = sm*m_Rp*Cp./(1 + sm*m_Rp*Cp);               % 필름 정전용량 + 부하 -> 고역통과 ~36 kHz
H2 = sm*m_R8*m_C1./(1 + sm*m_R8*m_C1);           % C1/R8 고역통과 1.6 Hz
H3 = 1./(1 + sm*m_R9*m_C3);                      % R9/C3 저역통과 8.8 Hz
Hmod = abs(H1.*H2.*H3*m_G);                      % AOUT/Vs  (U1B 대역폭 한계 ~5 kHz 미반영, 확인 필요)
% P2 (MCP6002 버퍼 + Rb=10 MOhm): 필름 -> Rb 고역통과 (Cx=기생)
Hp2 = abs(sm*10e6*(Cp+Cx)./(1 + sm*10e6*(Cp+Cx))) * Cp/(Cp+Cx);
figure('Name','SEN0209 module vs direct'); semilogx(fm, 20*log10(Hmod), fm, 20*log10(Hp2), 'LineWidth',1.4); grid on;
xlabel('Hz'); ylabel('gain to film voltage [dB]'); legend('SEN0209 AOUT (LM2904, 정지 0V, 양의 반파만)','P2: MCP6002 buffer, Rb=10 MOhm','Location','southeast');
title('모듈은 약 -29 dB 평탄(9 Hz~kHz), 직결은 ~0 dB (25 Hz 이상)');
fprintf('모듈 평탄 이득 = %.4f (%.1f dB), 3 Hz에서 %.1f dB, 1 Hz에서 %.1f dB\n', max(Hmod), 20*log10(max(Hmod)), ...
        20*log10(interp1(fm,Hmod,3)), 20*log10(interp1(fm,Hmod,1)));
fprintf('=> 모듈 AOUT은 필름 신호를 약 1/27로 줄이고 음의 반파를 자름. 약한 진동은 ADC 분해능(5V/16383=0.31 mV) 아래로 묻힘.\n');

%% 1) 합성 신호 (가정 파라미터 -> 실측으로 교체)
fsim = 50e3; T = 3; t = (0:1/fsim:T-1/fsim)';  rng(1);
% (a) shake: 3 Hz 왕복에 의한 변형 + 내용물 슬로싱 감쇠진동(f0=6Hz, zeta 변화)
shake = @(zeta) 0.3*sin(2*pi*3*t) + 0.2*exp(-zeta*2*pi*6*t).*sin(2*pi*6*sqrt(1-zeta^2)*t);
% (b) tap: 컵벽 감쇠정현파 (빈컵 2.4kHz 느리게 감쇠 / 액체 2.0kHz 빠르게 감쇠)
tap = @(f0,tau) 1.0*exp(-t/tau).*sin(2*pi*f0*t).*(t>=0);
% (c) rub: 대역제한 잡음(거침 = 진폭 큼)
rub = @(amp) amp*filter(ones(1,20)/20,1,randn(size(t)));
% 한 신호열에 합성: 0~1s shake, 1.0~1.1 tap(t0=1.0), 1.5~3 s rub
x_shake = shake(0.15) .* (t<1);
tt = t-1.0; x_tap = (tt>=0) .* (exp(-tt/0.005).*sin(2*pi*2400*max(tt,0))) .* (t<1.4);
x_rub = rub(0.15) .* (t>=1.5);
x = 0.02*x_shake + 0.5*x_tap + 0.03*x_rub;      % [V] 필름 개방전압 가정 (5g 가속 등 실측 필요)

%% 2) RL별 HPF 통과 후 (1차 RC 재귀식)
Y = zeros(numel(t), numel(RLlist));
for k = 1:numel(RLlist)
    tauRC = RLlist(k)*(Cp+Cx);  a = tauRC/(tauRC + 1/fsim);
    y = zeros(size(x));
    for n = 2:numel(x), y(n) = a*(y(n-1) + x(n) - x(n-1)); end
    % 버퍼 후 Cp:Cx 분압 -> 신호 감쇠
    Y(:,k) = y * Cp/(Cp+Cx);
end
% shake 구간(0~1s) RMS 비교: 낮은 RL이면 shake 정보가 사라짐
ish = (t<0.9);
for k = 1:numel(RLlist)
    fprintf('RL=%5.0f MOhm : shake구간 RMS = %.3e V,  tap 피크 = %.3e V\n', ...
        RLlist(k)/1e6, rms(Y(ish,k)), max(abs(Y(t>1&t<1.1,k))));
end
figure('Name','Piezo after HPF'); 
for k = 1:numel(RLlist), subplot(numel(RLlist),1,k); plot(t, Y(:,k)); grid on; ylabel('V');
    title(sprintf('RL = %g MOhm (fc=%.1f Hz)', RLlist(k)/1e6, fc(k))); end
xlabel('t [s]');

%% 3) 안티앨리어싱 + ADC (바이어스 2.5V, 14bit, 0~5V)
fsList = [2000 5000];  fcAA = [800 1500];   % 샘플링/RC 코너 후보
y = Y(:,2);                                  % RL=10MOhm 경우로 예시
tone = 0.2*sin(2*pi*4000*t);                 % 4kHz 간섭음(모터/구조 공진 가정)
for m = 1:numel(fsList)
    fs = fsList(m);
    a = (2*pi*fcAA(m)/fsim)/(1+2*pi*fcAA(m)/fsim);   % 1차 LPF 재귀 계수
    z = zeros(size(y)); u = y + tone;
    for n = 2:numel(u), z(n) = z(n-1) + a*(u(n)-z(n-1)); end
    step = round(fsim/fs);  zs = z(1:step:end);
    V = 2.5 + zs; V = min(max(V,0),5);
    code = round(V/5*(2^14-1));                      % 14bit 양자화
    fprintf('fs=%d Hz, RC fc=%d Hz : alias 성분 감쇠 = %.1f dB (4kHz 톤 기준), 사용 코드폭 = %d LSB\n', ...
        fs, fcAA(m), -20*log10(1/sqrt(1+(4000/fcAA(m))^2)), max(code)-min(code));
    figure('Name',sprintf('ADC fs=%d',fs));
    [P,f] = periodogram(zs - mean(zs), [], [], fs);   % Signal Processing Toolbox 필요
    plot(f, 10*log10(P+eps)); grid on; xlabel('Hz'); ylabel('dB'); title(sprintf('fs=%d Hz spectrum',fs));
end

%% 4) tap 응답 특징 (고체/액체 구분용 감쇠율) 추출 예
seg = Y(t>1.0 & t<1.05, 2);  env = abs(hilbert(seg));     % hilbert: Signal Processing Toolbox
tseg = (0:numel(seg)-1)'/fsim;  pf = polyfit(tseg(env>0.05*max(env)), log(env(env>0.05*max(env))), 1);
fprintf('추정 감쇠 시정수 tau = %.2f ms (입력 5 ms)\n', -1e3/pf(1));
