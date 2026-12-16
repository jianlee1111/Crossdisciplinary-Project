%% sim1_fsr_divider.m  --  FSR(RA18) 분압회로 설계 (UNO R4: Vin=5V, 14bit ADC)
% 목적: Rc(풀다운) 값을 정해서 "찌그러짐 임계 근처"의 힘 해상도를 최대화
% 주의: 마블덱스 PDF 3p의 수식 Vout=Vin*Ra/(Ra+Rc)는 같은 페이지 회로도(FSR이 Vin쪽, Rc가 GND쪽)와
%       모순됨. 회로도대로면 Vout = Vin*Rc/(Ra+Rc). 여기서는 회로도 기준.
clear; clc; close all;

Vin = 5;  Nbit = 14;  LSB = Vin/(2^Nbit-1);

%% 1) 데이터시트 p.3 그래프(Rc=10k, Vin=5V)를 눈으로 읽은 점 -> FSR 저항 R(F) 맞춤
% (눈대중 값이므로 실제 부품은 반드시 분동으로 재보정할 것 -> 아래 6) 참고)
Fg = [100 300 500 1000];          % [gf]
Vg = [3.2 3.65 3.85 4.15];        % [V]
Ra_g = 10e3*(Vin./Vg - 1);        % 분압식 역산
p = polyfit(log(Fg), log(Ra_g), 1);
Rfsr = @(F) exp(polyval(p, log(F)));      % F[gf] -> R[ohm]
fprintf('R(F) = exp(%.3f)*F^(%.3f) ohm  (F in gf)\n', p(2), p(1));

%% 2) Rc 후보별 전압 곡선
F = logspace(log10(10), log10(4000), 400);
RcList = [1e3 2.2e3 4.7e3 10e3 22e3 47e3];
figure('Name','FSR Vout');
for k = 1:numel(RcList)
    Vout = Vin*RcList(k)./(Rfsr(F)+RcList(k));
    semilogx(F, Vout, 'LineWidth',1.4); hold on;
end
grid on; xlabel('Force [gf]'); ylabel('Vout [V]');
legend(arrayfun(@(r) sprintf('Rc=%.4g k',r/1e3), RcList, 'UniformOutput',false), 'Location','southeast');
title('FSR divider output (Vin=5V)');

%% 3) 힘 해상도 [gf/LSB] = (dF/dV)*LSB  -> 작을수록 좋음
figure('Name','FSR resolution');
for k = 1:numel(RcList)
    Rc = RcList(k);
    dVdF = gradient(Vin*Rc./(Rfsr(F)+Rc), F);
    resol = LSB./abs(dVdF);
    loglog(F, resol, 'LineWidth',1.4); hold on;
end
grid on; xlabel('Force [gf]'); ylabel('Resolution [gf / LSB]');
title('FSR force resolution (ideal 14bit, noise 제외)');

%% 4) 관심 구간 [Fmin Fmax]에서 최악 해상도가 가장 좋은 Rc 탐색
Fmin = 50; Fmax = 1500;           % squeeze 구간 가정(그리퍼 실제 힘 확인 후 수정)
Rscan = logspace(2.5, 5, 200);
ii = (F>=Fmin & F<=Fmax);
worst = zeros(size(Rscan)); satur = zeros(size(Rscan));
for k = 1:numel(Rscan)
    V = Vin*Rscan(k)./(Rfsr(F)+Rscan(k));
    r = LSB./abs(gradient(V,F));
    worst(k) = max(r(ii));
    satur(k) = max(V(ii))/Vin;    % 4.8V(96%) 넘으면 포화 위험
end
[~,ib] = min(worst);
fprintf('구간 %d~%d gf 최악 해상도 최소 Rc = %.2f kOhm (%.3f gf/LSB), 최대 V/Vin = %.2f\n', ...
    Fmin, Fmax, Rscan(ib)/1e3, worst(ib), satur(ib));
figure('Name','Rc scan'); semilogx(Rscan/1e3, worst,'LineWidth',1.4); grid on;
xlabel('Rc [k\Omega]'); ylabel('worst gf/LSB in band'); title('Rc 선택');

%% 5) 실제 오차원: ADC 잡음 + 드리프트 + 온도
nLSB = 3;                          % ADC 잡음(가정 3 LSB rms) -> 측정 후 교체
Rc = 4.7e3;                        % 선택값(위 4 결과와 비교해 확정; 2.2k/4.7k/10k 비교)
Fhold = 500;                       % [gf] 일정 힘 유지
t = logspace(-1, 1, 100);          % 0.1~10 s
drift = 0.05*log10(t/0.1);         % 데이터시트: <5%/log10(time) (최악)
Fest = Fhold*(1+drift);
fprintf('유지 중 드리프트: 0.1->10 s 에서 최대 %.1f %% 변화 (최악)\n', 100*max(drift));
fprintf('온도영향 <=10%%, 습도영향 <=20%%, 출력편차 <=20%% -> 절대힘 신뢰 X, 상대변화(찌그러짐 변곡)에 사용\n');
fprintf('동작온도 -20~60C : 뜨거운 컵(표면>55C) 접촉 시 FSR 보호 필요(실리콘/카프톤 단열, 접촉시간 제한)\n');

%% 6) 보정(분동) -> 파워법칙 재맞춤 (측정 후 사용)
% W = [0 50 100 200 500 1000]; Vm = [ ... ];   % 분동[gf]와 측정 전압
% Ra = Rc*(Vin./Vm-1);  pcal = polyfit(log(W(2:end)), log(Ra(2:end)), 1);
