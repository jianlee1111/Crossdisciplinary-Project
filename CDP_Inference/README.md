# CDP_Inference | STEP 01

## 범위
독립 Inference 프로젝트의 모델/설정 통합 단계이다. 선택된 학습 Artifact 5개를 원본 바이트 그대로 보존했다.
Temperature bundle 안의 pooled Ridge는 원본 보존을 위해 함께 존재하지만 로더는 세 Material expert만 노출한다.
재학습, 모델 재선정, 자동 fallback, 실험 수집, GUI, Raw-to-Feature는 이 단계에서 실행하지 않는다.
실제 모델 로드 검증은 정확한 기록 Runtime에서 수행해야 한다. 배포 승인은 아직 False이다.
연구 프로젝트의 raw/, models/, data/, main.py는 변경하지 않는다.

## 설치 / 실행
1. ZIP을 풀어 CDP_Inference 폴더를 VS Code에서 연다. 기존 Partial 버전 대신 새 폴더를 사용한다.
2. `python main.py --check`
   표준 라이브러리만으로 모델/Contract Hash와 스케줄을 검사한다.
   STATIC CHECK: PASS는 실제 모델 로드 성공이나 배포 승인을 의미하지 않는다.
3. 기존 CDP_machinelearning, CDP_Content 각각의 **학습에 사용한** Python 환경에서
   `python -c "import sys; print(sys.executable)"`
   로 실제 Python 실행 파일 경로를 확인한다.
4. CDP_Inference에서
   `python main.py --verify-models --core-python "실제 기존 Python 경로" --content-python "실제 Content Python 경로"`
   실행한다. 또는 configs/inference.json runtime의 core_python/content_python을 수정해 `python main.py --verify-models`를 사용한다.
   각 런타임은 독립 subprocess에서 로드/검증한다. 정확한 버전이 다르면 joblib.load 이전에 차단한다.
   requirements-core.txt와 requirements-content.txt는 Manifest 기록을 옮긴 파일이며 설치 가능성을 검증한 것은 아니다.
   원래 학습 환경이 사라졌다면 기존 환경을 변경하지 말고 별도 환경을 구성해야 한다.
   Joblib은 신뢰할 수 있는 본인 모델만 사용한다.
5. STATIC CHECK와 STEP 01 MODEL RUNTIME CHECK 로그를 공유한다.
   두 Runtime 모두 PASS해야 STEP 01 Runtime 검증이 완료된다. 이 경우에도 STEP 02~04가 남아 있어 배포는 미승인이다.

## 스케줄
configs(4).zip에 JSON이 없어서 실제 기록 72개와 일치한 DEFAULT_CONFIG를 JSON으로 저장했다.
159.8초 P002. 실제 로봇의 현재 스케줄이 바뀌지 않았는지 수집 전에 확인한다.
기존 logical schedule의 Content sensor A 표기는 보존한다. sensor_contract.json의 실제 Stream은 C이다.
새 Content의 piezo1/POS_V2/500Hz를 사용한다. 사용자가 Shake 속도 및 동작 동일함을 확인했다.
Robot은 별도 실행이며 자동 동기화되지 않는다. GUI와 수집은 STEP 02에서 구현한다.

## Runtime 검증 범위
Core 4개 대상: 실제 보관 Feature vector로 모델 로드, 입력 순서/폭/클래스 확인, finite prediction smoke.
Temperature: 세 expert를 각각 smoke check하고 Material 미지정 시 ABSTAIN 확인.
Content: 최종 신규 Test의 보관 Feature와 RF7 예측값 12개를 Manifest로 연결하여 동일 예측 재현 확인.
Core 보관 예측 자료 중 이전 run 또는 Hash 불일치 자료는 정답 기준으로 쓰지 않는다.
Raw-to-Feature 수치 재현, 통합 로봇 성능, Windows/Arduino/GUI 검증은 이후 단계다.

## Port
configs/inference.json의 acquisition.port 기본값 COM16.
현재 --check/--verify-models는 Arduino에 연결하지 않는다.
