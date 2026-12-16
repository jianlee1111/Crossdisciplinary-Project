%% sim3_fdc1004_electrode.m  --  FDC1004 전극 정전용량 (내용물/벽 재질) + CAPDAC + 신호대잡음
% 모델: 손가락 안쪽 구리테이프 전극(10mm x 25mm)이 [공기틈 g] + [컵벽 t,eps_w] + [내용물] 을 본다.
%       C = k*eps0*A / ( g + t/eps_w + d/eps_l )     (직렬 유전체 근사, k=프린징 보정 0.2~1)
% 한계: 평행판 근사라 실제 절대값은 틀림 -> '순서/규모'를 보는 용도, 절대값은 실측으로 보정.
clear; clc; close all;
eps0 = 8.854e-12; A = 10e-3*25e-3;
g = 0.2e-3;  d = 10e-3;                          % 공기틈(실리콘/카프톤 포함) / 유효 침투깊이
walls = struct('name',{'paper','plastic','glass'}, 't',{0.3e-3,1.0e-3,2.0e-3}, 'eps',{3,2.8,6});
fills = struct('name',{'empty','oil','honey','water'}, 'eps',{1,3,20,80});
kfr = [0.2 0.5 1.0];                              % 프린징/평행판 오차 범위

fprintf('\n[ΔC(채운것-빈컵) pF], k = 0.2 / 0.5 / 1.0\n');
for w = 1:numel(walls)
  for f = 2:numel(fills)
    C  = @(ef) eps0*A./(g + walls(w).t/walls(w).eps + d/ef);
    dC = (C(fills(f).eps) - C(1)) * 1e12;
    fprintf('%-8s %-6s : %5.2f / %5.2f / %5.2f pF\n', walls(w).name, fills(f).name, kfr(1)*dC, kfr(2)*dC, kfr(3)*dC);
  end
end

%% CAPDAC: 측정범위 ±15 pF, CAPDAC 0~96.875 pF (3.125 pF 단계) 로 기생 오프셋 상쇄
Cpar = 8e-12 + 0.05e-9*0.3 + 4e-12;               % 빵판/전극/배선 + 케이블 0.3m(실드 구동 시 잔류) 가정 ≈ 0.03 nF
Cbase = Cpar + 0.21e-12;                           % 빈컵 기준
code = min(31, round(Cbase/3.125e-12));
fprintf('\nCbase≈%.1f pF -> CAPDAC code=%d (%.3f pF), 잔여=%.2f pF (범위 ±15 pF 이내여야 함)\n', ...
        Cbase*1e12, code, code*3.125, (Cbase-code*3.125e-12)*1e12);

%% 분해능/잡음 (데이터시트 미첨부 -> 값은 가정, 확인 필요)
noise_fF = [0.5 1.0 2.0];                          % 100/200/400 S/s 에서의 rms 잡음 가정
SR = [100 200 400];
dC_texture_fF = 20;                                % 거친/매끈 패치의 용량 변조 가정 (실측 필요)
for k=1:3
  fprintf('%3d S/s: 잡음 %.1f fF -> texture 변조 %.0f fF 의 SNR = %.1f dB, 내용물 ΔC(≈1 pF) SNR = %.1f dB\n', ...
      SR(k), noise_fF(k), dC_texture_fF, 20*log10(dC_texture_fF/noise_fF(k)), 20*log10(1000/noise_fF(k)));
end
fprintf('Nyquist(400 S/s)=200 Hz : 문지르기 속도 v[mm/s] / 패치 피치 p[mm] 가 200 Hz 미만이어야 함\n');
v = 50; pitch = [0.5 1 2];                         % 문지르기 속도 50 mm/s 가정
fprintf('v=%d mm/s, 피치 %.1f/%.1f/%.1f mm -> 공간주파수 %.0f/%.0f/%.0f Hz\n', v, pitch, v./pitch);
