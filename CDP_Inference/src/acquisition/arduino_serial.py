
# ============================================================
# CDP - Arduino Binary Serial Receiver
#
# 목적:
#   Arduino의 바이너리 센서 데이터를 Python으로 수신한다.
#
# Arduino Protocol:
#   26-byte fixed packet, Sync A5 5A, CRC16/CCITT-FALSE
#
# 지원 스트림:
#   A: FSR (50Hz)
#   B: MPU-6050 (200Hz)
#   C: Piezo (500Hz)
#   T: Temperature (4Hz)
#   S: Sampling statistics
#   D: Diagnostics
#   E: IMU events
#
# 구현:
#   1. Serial Port 연결
#   2. 바이너리 패킷 수신 및 버퍼 관리
#   3. Sync / CRC 검사
#   4. 센서 데이터 변환
#   5. Sequence 누락 검사
#   6. 수신 시간 기록
#   7. 단독 수신 테스트
#
# 별도 모듈 담당:
#   - CSV 저장
#   - Trial ID
#   - ROS2 동기화
#   - Phase 관리
# ============================================================

import argparse
import math
import struct
import time
from collections import Counter, deque

import serial
from serial.tools import list_ports


# ============================================================
# 0. Configuration
# ============================================================

DEFAULT_BAUD_RATE = 460800
STARTUP_DELAY = 2.0
SERIAL_TIMEOUT = 0.1

FRAME_SIZE = 26
SYNC = b"\xA5\x5A"

VALID_TYPES = frozenset("ABCTSED")

SENSOR_NAMES = {
    1: "A",
    2: "B",
    3: "C",
    4: "T"
}

EVENT_NAMES = {
    1: "IMU_CONNECTION_LOST",
    2: "IMU_INITIALIZED",
    3: "IMU_INITIALIZATION_FAILED"
}

TARGET_HZ = {
    "A": 50,
    "B": 200,
    "C": 500,
    "T": 4
}

MAX_READ_BYTES = 4096


# ============================================================
# 1. Serial Port Search
# ============================================================

def show_serial_ports():
    """
    컴퓨터에 연결된 Serial Port를 출력한다.
    """

    ports = list(list_ports.comports())

    print("\n=== Available Serial Ports ===")

    if not ports:
        print("No serial ports found.")
        return

    for port in ports:
        print(f"{port.device}: {port.description}")


# ============================================================
# 2. Serial Connection
# ============================================================

def connect_arduino(
    port,
    baud_rate=DEFAULT_BAUD_RATE
):
    """
    Arduino Serial Port 연결.

    반환:
        pyserial Serial 객체

    main.py의 기존 호출 방식과 호환된다.
    """

    connection = serial.Serial(
        port=port,
        baudrate=baud_rate,
        timeout=SERIAL_TIMEOUT
    )

    try:
        # 일부 보드는 연결 시 재시작한다.
        time.sleep(STARTUP_DELAY)

        # 시작 전에 수신된 데이터 제거
        connection.reset_input_buffer()

        # 연결별 독립적인 바이너리 디코더
        connection._cdp_decoder = BinaryDecoder()

    except Exception:
        connection.close()
        raise

    print(
        f"Connected: {port} / {baud_rate} baud "
        f"(binary v1)"
    )

    return connection


# ============================================================
# 3. CRC16 Validation
# ============================================================

def crc16_ccitt(data):
    """
    CRC16/CCITT-FALSE.

    Polynomial: 0x1021
    Initial:    0xFFFF

    Arduino 코드의 CRC 계산 방식과 동일하다.
    """

    crc = 0xFFFF

    for value in data:

        crc ^= value << 8

        for _ in range(8):

            if crc & 0x8000:
                crc = (
                    (crc << 1) ^ 0x1021
                ) & 0xFFFF

            else:
                crc = (crc << 1) & 0xFFFF

    return crc


# ============================================================
# 4. Binary Packet Decoding
# ============================================================

def decode_frame(packet):
    """
    검증된 26바이트 패킷을 Dictionary로 변환한다.

    패킷 구성:
        0~1   Sync
        2     Type
        3     Flags
        4~7   Sequence
        8~11  Arduino time_us
        12~23 Payload
        24~25 CRC16

    반환:
        센서 또는 진단 데이터 Dictionary
    """

    if (
        len(packet) != FRAME_SIZE
        or packet[:2] != SYNC
    ):
        raise ValueError(
            "Invalid frame header or length"
        )

    sensor_type = chr(packet[2])

    if sensor_type not in VALID_TYPES:
        raise ValueError(
            "Unknown packet type"
        )

    received_crc = struct.unpack_from(
        "<H", packet, 24
    )[0]

    calculated_crc = crc16_ccitt(
        packet[:24]
    )

    if calculated_crc != received_crc:
        raise ValueError(
            "CRC mismatch"
        )

    flags = packet[3]

    sequence, time_us = struct.unpack_from(
        "<II", packet, 4
    )

    payload = packet[12:24]

    data = {
        "sensor_type": sensor_type,
        "time_us": time_us,
        "sequence": sequence,
        "flags": flags
    }

    # --------------------------------------------------------
    # A: FSR
    # --------------------------------------------------------

    if sensor_type == "A":

        fsr = struct.unpack_from(
            "<H", payload, 0
        )[0]

        data["fsr"] = fsr

    # --------------------------------------------------------
    # B: MPU-6050
    # --------------------------------------------------------

    elif sensor_type == "B":

        ax, ay, az, gx, gy, gz = struct.unpack(
            "<6h", payload
        )

        # Arduino에서 정수로 변환한 배율 복원
        data.update({
            "ax": ax / 1000.0,
            "ay": ay / 1000.0,
            "az": az / 1000.0,
            "gx": gx / 10.0,
            "gy": gy / 10.0,
            "gz": gz / 10.0
        })

    # --------------------------------------------------------
    # C: Piezo
    # --------------------------------------------------------

    elif sensor_type == "C":

        piezo1, piezo2 = struct.unpack_from(
            "<HH", payload, 0
        )

        data.update({
            "piezo1": piezo1,
            "piezo2": piezo2
        })

    # --------------------------------------------------------
    # T: Temperature
    # --------------------------------------------------------

    elif sensor_type == "T":

        invalid = bool(flags & 1)

        raw_temp = struct.unpack_from(
            "<h", payload, 0
        )[0]

        data.update({
            "temp_C": (
                None
                if invalid
                else raw_temp / 100.0
            ),
            "valid": not invalid
        })

    # --------------------------------------------------------
    # S: Sampling Statistics
    # --------------------------------------------------------

    elif sensor_type == "S":

        measured, missed, late, dropped = (
            struct.unpack("<HHII", payload)
        )

        data.update({
            "stream": SENSOR_NAMES.get(flags),
            "measured": measured,
            "missed": missed,
            "max_late_us": late,
            "queue_drops": dropped
        })

    # --------------------------------------------------------
    # D: Diagnostics
    # --------------------------------------------------------

    elif sensor_type == "D":

        imu_us, high_water, queued, meta_drops = (
            struct.unpack("<IHHI", payload)
        )

        data.update({
            "imu_update_max_us": imu_us,
            "queue_high_water": high_water,
            "queue_count": queued,
            "dropped_meta": meta_drops
        })

    # --------------------------------------------------------
    # E: IMU Events
    # --------------------------------------------------------

    elif sensor_type == "E":

        code = struct.unpack_from(
            "<H", payload, 0
        )[0]

        data.update({
            "event_code": code,
            "event": EVENT_NAMES.get(
                code, "UNKNOWN"
            )
        })

    return data


# ============================================================
# 5. Binary Stream Decoder
# ============================================================

class BinaryDecoder:
    """
    Serial 바이트 스트림을 패킷 단위로 복원한다.

    주요 기능:
        - 분할 수신 처리
        - Sync 탐색
        - CRC 검사
        - 손상 패킷 건너뛰기
        - Sequence 누락 검사
        - 수신 패킷 임시 보관
    """

    def __init__(self):

        self.buffer = bytearray()
        self.pending = deque()

        self.packet_counts = Counter()

        self.crc_errors = 0
        self.resync_bytes = 0
        self.sequence_gaps = 0

        self.last_sequence = None

    def feed(self, chunk, received_at=None):
        """
        새로 수신한 바이트를 내부 버퍼에 추가한다.

        완성된 패킷은 pending에 저장한다.
        """

        if not chunk:
            return

        if received_at is None:
            received_at = time.perf_counter()

        self.buffer.extend(chunk)

        while len(self.buffer) >= 2:

            position = self.buffer.find(SYNC)

            # Sync를 찾지 못한 경우
            if position < 0:

                # 다음 chunk와 연결될 수 있으므로
                # 마지막 1바이트는 보존
                removed = len(self.buffer) - 1

                if removed:
                    del self.buffer[:removed]
                    self.resync_bytes += removed

                break

            # Sync 앞의 불필요한 바이트 제거
            if position:

                del self.buffer[:position]

                self.resync_bytes += position

            # 아직 패킷 길이에 도달하지 않은 경우
            if len(self.buffer) < FRAME_SIZE:
                break

            frame = bytes(
                self.buffer[:FRAME_SIZE]
            )

            try:
                data = decode_frame(frame)

            except ValueError:

                # 손상되었거나 잘못 정렬된 패킷
                self.crc_errors += 1

                # 1바이트만 제거 후 Sync 재탐색
                del self.buffer[0]

                self.resync_bytes += 1

                continue

            # 정상 패킷 소비
            del self.buffer[:FRAME_SIZE]

            # ------------------------------------------------
            # Sequence gap 검사
            # ------------------------------------------------

            sequence = data["sequence"]

            if self.last_sequence is not None:

                difference = (
                    sequence - self.last_sequence
                ) & 0xFFFFFFFF

                if 1 < difference < 0x80000000:

                    self.sequence_gaps += (
                        difference - 1
                    )

            self.last_sequence = sequence

            self.packet_counts[
                data["sensor_type"]
            ] += 1

            # PC에서 chunk를 받은 시각
            # 실제 센서 측정 시각과는 구분
            data["receive_time_s"] = received_at

            self.pending.append(data)

    def get_stats(self):
        """
        현재까지의 수신 통계를 반환한다.
        """

        return {
            "packet_counts": dict(
                self.packet_counts
            ),
            "sequence_gaps": self.sequence_gaps,
            "crc_errors": self.crc_errors,
            "resync_bytes": self.resync_bytes,
            "queued_decoded_packets": len(
                self.pending
            )
        }


# ============================================================
# 6. Receiver Management
# ============================================================

def _decoder_for(connection):
    """
    Serial 연결에 대응하는 Decoder를 반환한다.
    """

    decoder = getattr(
        connection,
        "_cdp_decoder",
        None
    )

    if decoder is None:

        decoder = BinaryDecoder()

        connection._cdp_decoder = decoder

    return decoder


def get_receiver_stats(connection):
    """
    수신 패킷 수, CRC 오류, Sequence 누락 등을 확인한다.
    """

    return _decoder_for(
        connection
    ).get_stats()


def reset_receiver(connection):
    """
    Serial 버퍼와 Python 내부 수신 버퍼를 초기화한다.

    실험 시작 시 오래된 데이터를 제거할 때 사용.

    주의:
        Arduino의 Timestamp 자체는 초기화되지 않는다.
    """

    connection.reset_input_buffer()

    connection._cdp_decoder = BinaryDecoder()


# ============================================================
# 7. Data Receiving
# ============================================================

def read_sensor_data(connection):
    """
    바이너리 패킷 1개를 수신하고 Dictionary로 반환한다.

    반환:
        정상 수신 -> Dictionary
        Timeout  -> None

    기존 main.py 호출 방식 유지:
        data = read_sensor_data(connection)

    반환 데이터 종류:
        A, B, C, T: 센서 데이터
        S, D, E: 통계 / 이벤트

    time_us:
        Arduino가 측정한 시각 (microseconds)

    receive_time_s:
        Python이 수신한 시각 (perf_counter)
        정확한 센서 측정 시각은 아님
    """

    decoder = _decoder_for(connection)

    # 이미 완성된 패킷이 있으면 우선 반환
    if decoder.pending:
        return decoder.pending.popleft()

    # Serial 수신 버퍼에 들어온 데이터 크기
    waiting = connection.in_waiting

    # 한 번에 최대 4096바이트 읽기
    read_size = min(
        max(waiting, 1),
        MAX_READ_BYTES
    )

    raw = connection.read(read_size)

    if not raw:
        return None

    # 바이너리 데이터 분석
    decoder.feed(
        raw,
        time.perf_counter()
    )

    # 정상 패킷이 발견된 경우 반환
    if decoder.pending:
        return decoder.pending.popleft()

    return None


# ============================================================
# 8. Demo Packet Generation
# ============================================================

def _make_demo_frame(
    sensor_type,
    sequence,
    timestamp,
    payload=b"",
    flags=0
):
    """
    테스트 전용 가상 바이너리 패킷 생성.

    실제 수집 데이터에는 사용하지 않는다.
    """

    if len(payload) > 12:
        raise ValueError(
            "Payload must be <=12 bytes"
        )

    frame = (
        SYNC
        + bytes((ord(sensor_type), flags))
        + struct.pack(
            "<II",
            sequence,
            timestamp
        )
        + payload.ljust(
            12,
            b"\x00"
        )
    )

    return frame + struct.pack(
        "<H",
        crc16_ccitt(frame)
    )


# ============================================================
# 9. Demo Test
# ============================================================

def run_demo():
    """
    Arduino 연결 없이 바이너리 파싱 기능을 확인한다.
    """

    decoder = BinaryDecoder()

    examples = [
        _make_demo_frame(
            "A", 0, 1020000,
            struct.pack("<H", 465)
        ),
        _make_demo_frame(
            "B", 1, 1025000,
            struct.pack(
                "<6h",
                20, -10, 1000,
                1, 2, 3
            )
        ),
        _make_demo_frame(
            "C", 2, 1026000,
            struct.pack("<HH", 7230, 0)
        ),
        _make_demo_frame(
            "T", 3, 1250000,
            struct.pack("<h", 2325)
        ),
        _make_demo_frame(
            "T", 4, 1500000,
            flags=1
        ),
        _make_demo_frame(
            "S", 5, 5000000,
            struct.pack(
                "<HHII",
                2500, 0, 798, 0
            ),
            flags=3
        ),
        _make_demo_frame(
            "D", 6, 5000001,
            struct.pack(
                "<IHHI",
                541, 9, 4, 0
            )
        )
    ]

    raw = b"\x00" + b"".join(examples)

    # 데이터를 일부러 7바이트씩 분할
    # 분할 수신 상황에서도 복원이 가능한지 확인
    for index in range(0, len(raw), 7):

        decoder.feed(
            raw[index:index + 7]
        )

    print(
        "\n=== Binary Parsing Demo "
        "(Synthetic Data) ==="
    )

    while decoder.pending:

        print(
            decoder.pending.popleft()
        )

    print(
        "\nReceiver stats:",
        decoder.get_stats()
    )


# ============================================================
# 10. Continuous Receiving Test
# ============================================================

def run_serial_test(
    port,
    baud_rate,
    seconds
):
    """
    Arduino 바이너리 데이터를 실시간으로 수신한다.

    CSV는 저장하지 않는다.

    매 패킷을 출력하지 않고,
    5초마다 누적 수신 상태만 출력한다.
    """

    connection = None

    try:

        connection = connect_arduino(
            port,
            baud_rate
        )

        counts = Counter()

        latest_stats = {}

        started = time.perf_counter()

        next_report = started + 5.0

        print(
            "\n=== Arduino Binary Receiving Test ==="
        )

        print(
            "Press Ctrl+C to stop.\n"
        )

        while (
            seconds <= 0
            or time.perf_counter() - started < seconds
        ):

            data = read_sensor_data(connection)

            if data is not None:

                sensor_type = data["sensor_type"]

                counts[sensor_type] += 1

                # Arduino 샘플링 통계
                if sensor_type == "S":

                    latest_stats[
                        data["stream"]
                    ] = data

                # Arduino 진단 정보
                elif sensor_type == "D":

                    print(
                        "Diagnostics:",
                        {
                            key: data[key]
                            for key in (
                                "imu_update_max_us",
                                "queue_high_water",
                                "queue_count",
                                "dropped_meta"
                            )
                        }
                    )

                # IMU 상태 이벤트
                elif sensor_type == "E":

                    print(
                        "IMU event:",
                        data["event"]
                    )

            now = time.perf_counter()

            if now >= next_report:

                elapsed = now - started

                summary = " ".join(
                    (
                        f"{name}={counts[name]} "
                        f"(~{counts[name]/elapsed:.1f} Hz)"
                    )
                    for name in "ABCT"
                )

                print(
                    f"[{elapsed:.1f}s] {summary}"
                )

                for name in "ABCT":

                    stats = latest_stats.get(name)

                    if stats is not None:

                        print(
                            f"  {name}: "
                            f"measured={stats['measured']} "
                            f"missed={stats['missed']} "
                            f"queueDrops={stats['queue_drops']}"
                        )

                print(
                    "  Decoder:",
                    get_receiver_stats(connection)
                )

                next_report += 5.0

        print(
            "\nFinal counts:",
            dict(counts)
        )

        print(
            "Final receiver stats:",
            get_receiver_stats(connection)
        )

    except serial.SerialException as error:

        print(
            f"Serial connection error: {error}"
        )

    except KeyboardInterrupt:

        print(
            "\nStopped by user."
        )

    finally:

        if (
            connection is not None
            and connection.is_open
        ):

            connection.close()

            print(
                "Serial port closed."
            )


# ============================================================
# 11. Execution
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="CDP Arduino Binary Receiver"
    )

    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Arduino Serial Port, ex. COM16"
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUD_RATE
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=25.0,
        help="Test duration; 0 for unlimited"
    )

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    args = parser.parse_args()

    if args.demo:

        run_demo()

    elif args.port is None:

        show_serial_ports()

        print(
            "\nExample: "
            "python arduino_serial.py "
            "--port COM16 --seconds 25"
        )

    else:

        run_serial_test(
            args.port,
            args.baud,
            args.seconds
        )
