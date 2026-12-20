# CDP_Inference | STEP 02 (Acquisition / Live Monitoring)

## 범위와 상태
STEP 01 사용자 실행 로그: Core/Content 실제 학습 환경 로드 검증 PASS, Content 외부 예측 12/12 일치.
STEP 02는 Arduino 수집, 통합 GUI, 원본 CSV 저장, Robot CSV 입력 검사까지 구현한다.
STEP 03 예측 엔진은 아직 없으며 Robot 확인 후 예측하는 척하지 않는다. 배포 승인도 False이다.
기존 STEP01 README의 명령어와 모델/Contract는 그대로 유지한다.
기존 연구 프로젝트와 학습 모델은 수정하지 않는다.

## 설치 (Windows PowerShell, CDP_Inference 루트)
권장: GUI 전용 가상환경을 만들어 기존 두 학습 Runtime을 변경하지 않는다.
```
python -m venv .venv-gui
.\.venv-gui\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv-gui\Scripts\python.exe main.py --check
.\.venv-gui\Scripts\python.exe main.py --capture
```
실제 GUI 및 Arduino 연결은 Windows에서 검증해야 한다.
`--check`는 STEP01의 정적 검사이며 GUI 전용 환경에서 학습 Runtime 버전 차이가 보고되는 것은 정상이다.
`--verify-models`는 기존 두 Python 경로를 별도 subprocess로 실행한다. config에 사용자 확인 경로를 기록했다.
폴더 이동 또는 Python 재설치 시 `configs/inference.json`의 runtime 경로를 수정한다.
Arduino Port 변경: acquisition.port (기본 COM16). 460800 baud, P002, POS_V2, piezo1은 유지한다.

## 수집
1. 실제 로봇 스케줄이 P002 (159.8초)와 동일하고 Piezo 위치가 POS_V2인지 확인한다.
2. Arduino 연결 후 GUI에서 5초 precheck 완료를 기다린다.
3. READY에서 Enter 또는 Start를 누르며 로봇을 별도 실행한다. 로봇 제어/자동 동기화 없음.
4. 5개 그래프 (온도, FSR, IMU 가속도 XYZ, IMU 각속도 XYZ, Piezo 1/2)가 최근 5초 파형을 보여준다.
   화면 갱신 20Hz 목표, 수집 주파수는 T=4/A=50/B=200/C=500Hz. 두 Piezo 채널을 표시하나 저장은 piezo1만.
5. 수집은 별도 thread의 기존 Decoder/CSV Writer로 수행한다. UI는 bounded display snapshot만 읽는다.
   디스크 flush, OS/USB 지연 및 Python GIL 영향은 실장 검증 대상이다.
6. 종료 후 raw/Txxx/robot/에 현재 Trial Robot CSV를 한 개만 넣는다.
7. 해당 Robot이 현재 Trial에 대응하는지 직접 확인하고 Enter/Confirm을 누른다.
   CSV 형식, 관련 phase 및 timestamp, 채널 유효 행 수, 파일 Hash, 중복 파일을 검사한다.
   Robot의 실제 물리적 동일성과 시작 시각 동기화는 자동 검증되지 않는다.
8. Robot 승인 뒤 Next Trial/Enter는 새 precheck로 이동한다. 매번 Arduino 포트를 새로 연결한다.
   프로그램은 유지되며 기존 raw를 덮어쓰지 않는다. 중단 파일은 INCOMPLETE 상태로 보존한다.
   STEP02에는 모델 예측 및 result/summary.csv가 아직 없다.

## 파일
raw/Txxx/{temperature,material,stiffness,content,robot}/
raw/Txxx/acquisition_receipt.json: 원본 파일 SHA256, 측정 구간별 저장 수, 통신 오류, 완료 상태
raw/Txxx/robot_receipt.json: 수동 확인, Robot 파일 Hash, phase별 행 수 및 채널 상태
수집 구간의 nominal sample 수 8000 (Temperature 100, FSR stiffness 400, FSR material 950,
IMU material 3800, Content 2750). 실제 개수 차이는 진단 기록으로 남으며 최종 모델별 품질 게이트는 STEP03.
Robot이 없거나 잘못된 파일이면 WAITING_ROBOT에서 다시 입력 가능.
GUI를 닫으면 기존 수집 파일은 보존된다. 중단 Trial의 자동 재개는 구현하지 않았다.

## 테스트 범위
오프라인 자체 테스트 14개 통과, archived Robot CSV 72개 입력 검사 통과.
실제 Qt 화면, serial thread의 하드웨어 통신, 실시간 부하/손실, 실제 신규 trial은 미검증.
구체적인 사용자 검증은 새 Trial의 acquisition_receipt.json 및 robot_receipt.json과 console log로 진행.
