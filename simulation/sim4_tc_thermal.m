%% sim4_tc_thermal.m  --  K형 열전대(부착형) 접촉 응답과 '조기 추정' (TMP117 대체)
% 모델: T(t) = Tinf + (T0 - Tinf)*exp(-t/tau).  Tinf = 접촉 후 최종 도달온도(컵 표면)
% 열전대 판독 IC 가정: MAX6675(≈4.5 Hz, 0.25 C) 또는 MAX31855(≈10 Hz, 0.25 C)  -> 실제 모듈 확정 후 교체
% K형 표준오차 2.2 C 또는 0.75 % (첨부 표) -> '절대온도'가 아니라 뜨거움/차가움 구분 + 재질별 과도응답 특징용
clear; clc; close all; rng(2);
T0 = 25;  Tcup_list = [10 40 55];
tau_list = [0.3 1 3];                         % [s] 부착 패치 열시정수 가정 (실측 필수)
cfg = struct('name',{'MAX6675 4.5Hz','MAX31855 10Hz'}, 'fs',{4.5, 10}, 'q',{0.25, 0.25});
sigma = 0.25;                                 % 변환 잡음 rms [C] 가정
Twin = [0.5 1 2 4];                           % 피팅 창 [s]
for c = 1:numel(cfg)
  t = (0:1/cfg(c).fs:5)';
  err = zeros(numel(tau_list), numel(Twin));
  for i = 1:numel(tau_list)
    tau = tau_list(i);
    for j = 1:numel(Twin)
      eb = [];
      for Tcup = Tcup_list
        y = Tcup + (T0-Tcup)*exp(-t/tau) + sigma*randn(size(t));
        y = round(y/cfg(c).q)*cfg(c).q;      % 판독 양자화
        m = t <= Twin(j);  ex = exp(-t(m)/tau);
        Tb = sum((y(m)-T0*ex).*(1-ex))/sum((1-ex).^2);   % tau 기지 시 Tinf 최소제곱 닫힌해
        eb(end+1) = abs(Tb - Tcup);
      end
      err(i,j) = mean(eb);
    end
  end
  fprintf('\n[%s] 평균 |Tinf 오차| [C]  (행: tau=0.3/1/3 s, 열: 창 0.5/1/2/4 s)\n', cfg(c).name); disp(err);
end
fprintf('\nK형 약 41 uV/C : 25->60 C 구간 열기전력 약 1.0 -> 2.4 mV. 냉접점 보상 IC가 없으면 UNO ADC 직결 불가.\n');
fprintf('아날로그 앰프(AD8495류, 5 mV/C) + UNO 14bit ADC 이면 1 LSB = %.3f C, 더 빠른 응답(이 경우 별도 부품 필요).\n', 5/16383*1e3/5);
figure; t = (0:0.01:5)'; plot(t, 55+(T0-55)*exp(-t./tau_list), 'LineWidth',1.4); grid on;
xlabel('t [s]'); ylabel('T_{junction} [C]'); legend('tau=0.3','tau=1','tau=3'); title('55 C 컵 접촉 응답');
