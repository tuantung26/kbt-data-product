"""Build a small, machine-local Chrome extension kit using installed models."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shein_assistant_service import configuration


def state_expression():
    source = (ROOT/'extension/shein-assistant/state-reader.js').read_text(encoding='utf-8')
    prefix = 'export function readChallengeState()'
    assert source.count(prefix) == 1
    # The reader is a pure function: the debugger and early page probe share it.
    return source[source.index(prefix):].replace(prefix, 'function readChallengeState()', 1)


def build(output, config_path=None):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a new output directory')
    config = configuration(config_path or ROOT / '.assistant.local.json')
    source = ROOT / 'extension/shein-assistant'
    extension = output / 'extension'
    extension.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file() and not path.name.endswith(('.in', '.test.mjs')):
            shutil.copyfile(path, extension / path.name)
    state = state_expression()
    (extension / 'page_probe.js').write_text((source / 'page_probe.js.in').read_text().replace('__STATE_EXPRESSION__', state), encoding='utf-8')
    (extension / 'state.js').write_text('export const stateExpression = ' + json.dumps(state) + ';\n', encoding='utf-8')
    connection = {'baseURL': f"http://127.0.0.1:{config['port']}", 'token': config['token']}
    (extension / 'connection.js').write_text('export const connection = ' + json.dumps(connection) + ';\n', encoding='utf-8')
    candidates = [ROOT.parent / '.venv-cuda126/Scripts/python.exe', ROOT.parent / '.venv-camoucat/Scripts/python.exe', ROOT / '.venv/Scripts/python.exe']
    python = next((p for p in candidates if p.is_file()), None)
    if python is None:
        raise ValueError('No installed Python runtime found; set up requirements first')
    command = (f'@echo off\nchcp 65001 >nul\ncd /d "{ROOT}"\n'
               f'"{python}" -B shein_assistant_service.py --config "{Path(config_path or ROOT / ".assistant.local.json").resolve()}"\n'
               'pause\n')
    (output / 'START_ASSISTANT.cmd').write_bytes(command.replace('\n', '\r\n').encode('utf-8'))
    instructions = f'''SHEIN LOCAL ASSISTANT — Chrome / Edge / Brave

1. Chạy START_ASSISTANT.cmd, đợi dòng MODEL_READY và giữ cửa sổ dịch vụ mở. Lần đầu nạp model có thể mất vài chục giây.
2. Mở chrome://extensions (Edge: edge://extensions), bật Chế độ nhà phát triển.
3. Chọn Tải tiện ích đã giải nén / Load unpacked, chọn thư mục extension trong gói. Bản đã tạo trên máy này ở:
{extension}
4. Tải lại các tab SHEIN US đã mở trước khi cài tiện ích một lần. Các tab mới tự được theo dõi.
5. Bấm biểu tượng tiện ích để xem hàng đợi, tạm dừng hoặc kiểm tra lại.

Bản 0.4 có hồ sơ fingerprint mô phỏng lưu theo profile và dùng chung giữa các tab. Mở popup để đổi thủ công; tự đổi khi chuyển sang đăng nhập hoặc sau 3 phản hồi 9001 liên tiếp. Tự đổi tối đa 2 lần/30 phút và cách nhau ít nhất 90 giây; model không chắc không làm xoay fingerprint.
Tối đa 20 tab chờ ảnh/phản hồi độc lập; dịch vụ giữ 1 lượt GPU. Ảnh mới không bị giữ theo thời gian chờ 30 giây của ảnh cũ. Di chuyển ảnh do thanh debugger không được coi là CAPTCHA mới. Code 0 khởi tạo không được tính là pass.

Ảnh CAPTCHA chỉ ở RAM, không lưu ảnh hay dataset. Dùng chung model local đã có trên máy.
Theo dõi nhiều tab, tối đa 20 tab xử lý và 1 lượt GPU đồng thời. Giữ ảnh đã bị từ chối để tránh bấm lặp cùng đáp án; khi ảnh đổi thì xử lý tiếp. Không tự làm mới trang liên tục.
Chrome hiện thanh thông báo điều khiển tab khi công cụ xử lý. Hủy thanh này sẽ ngắt lượt xử lý.
Đổi được các trường mô phỏng: múi giờ, ngôn ngữ, số luồng CPU báo cáo và kích thước màn hình. Giữ User-Agent và Client Hints đúng phiên bản browser thật, giữ DPI và cookie đăng nhập.
Không đổi được toàn bộ fingerprint: GPU/WebGL, Canvas/Audio, TLS, IP, browser binary và cờ automation native vẫn giữ nguyên. Banner debugger được giữ để hồ sơ không mất giữa các lượt giải; tạm dừng sẽ tháo nó.
Không bảo đảm giải được mọi loại CAPTCHA. Kết quả model trước đây chưa đạt yêu cầu trên các mẫu mới.
Gói này dùng môi trường, model và đường dẫn hiện có trên máy này; không phải bản độc lập mang sang mọi máy.
Đóng cửa sổ dịch vụ hoặc tắt tiện ích để dừng. Tiện ích không mở thêm sản phẩm và không gửi dữ liệu lên 4Seller.
'''
    (output / 'HUONG_DAN.txt').write_text(instructions, encoding='utf-8')
    archive = output.parent / (output.name + '.zip')
    if archive.exists():
        raise ValueError('Archive path already exists')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as stream:
        for path in output.rglob('*'):
            if path.is_file():
                stream.write(path, str(Path(output.name) / path.relative_to(output)))
    return {'folder': str(output), 'zip': str(archive), 'bytes': archive.stat().st_size,
            'stores_captcha_images': False, 'fingerprint_rotation': True,'fingerprint_mode':'partial_cdp_emulation'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), ensure_ascii=True))
