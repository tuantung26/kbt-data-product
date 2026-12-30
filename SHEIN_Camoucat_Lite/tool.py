"""Unified CLI and Interactive Terminal Menu for SHEIN Camoucat Tools (Level A).

Usage:
  python tool.py menu                 # Interactive menu
  python tool.py web [--port 8787]    # Launch Local Web Dashboard (Level B)
  python tool.py status               # Show workspace, profiles, GPU, and outputs
  python tool.py listing [options]    # Crawl category / search listing
  python tool.py detail [options]     # Crawl product details by ID / enrich master CSV
  python tool.py stock [options]      # Crawl real-time stock & sizes
  python tool.py visual [options]     # Run local DINOv3 visual embeddings
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

BUNDLE_DIR = Path(__file__).resolve().parent
APP_DIR = BUNDLE_DIR / 'app'
sys.path.insert(0, str(APP_DIR))

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from tool_core import (
    build_command,
    list_output_files,
    list_profiles,
    load_crawl_config,
    load_tools_config,
    system_status,
)

console = Console()


def run_foreground(tool_name: str, params: dict) -> int:
    cmd, env_overrides, expected = build_command(tool_name, params)
    console.print(Panel.fit(
        f'[bold cyan]Tool:[/bold cyan] {tool_name}\n'
        f'[bold cyan]Output dự kiến:[/bold cyan] {expected}\n'
        f'[dim]Nhấn Ctrl+C để dừng an toàn.[/dim]',
        title='Đang khởi chạy',
        border_style='cyan',
    ))
    env = os.environ.copy()
    env.update(env_overrides)
    try:
        completed = subprocess.run(cmd, cwd=str(BUNDLE_DIR), env=env)
        return completed.returncode
    except KeyboardInterrupt:
        console.print('\n[yellow]Đã dừng bởi người dùng (Ctrl+C).[/yellow]')
        return 130


def show_status() -> None:
    st = system_status()
    table = Table(title='Trạng thái hệ thống SHEIN Camoucat Tools', show_header=False, border_style='blue')
    table.add_column('Mục', style='bold cyan')
    table.add_column('Giá trị')
    table.add_row('Thư mục làm việc', st['workspace'])
    table.add_row('Python', st['python'])
    table.add_row('GPU / CUDA', f"{st['gpu'] or 'CPU'} (CUDA: {'OK' if st['cuda_available'] else 'Không'})")
    table.add_row('Proxy slots', str(st['proxy_slots']))
    table.add_row('Profiles đã khởi tạo', f"{st['profiles_initialized']} / {st['profiles_total']}")
    table.add_row('Master CSV (data_crawl.csv)', f"{st['master_csv_mb']} MB" if st['master_csv_exists'] else 'Chưa có')
    console.print(table)

    outputs = list_output_files()[:10]
    if outputs:
        ot = Table(title='10 file kết quả gần nhất', border_style='green')
        ot.add_column('File', style='green')
        ot.add_column('Dung lượng', justify='right')
        ot.add_column('Cập nhật')
        for item in outputs:
            mb = item['size_bytes'] / (1024 * 1024)
            size_str = f'{mb:.2f} MB' if mb >= 1 else f"{item['size_bytes'] / 1024:.1f} KB"
            ot.add_row(item['path'], size_str, item['modified'])
        console.print(ot)


def interactive_menu() -> int:
    cfg = load_tools_config()
    crawl_cfg = load_crawl_config()
    while True:
        console.print()
        console.print(Panel(
            '[bold white]1.[/bold white] [cyan]Cào Danh Mục / Tìm Kiếm[/cyan] (nhanh: tên, giá, rating, ảnh, link)\n'
            '[bold white]2.[/bold white] [cyan]Cào Chi Tiết Theo ID / Enrich Master CSV[/cyan] (1 hoặc nhiều worker)\n'
            '[bold white]3.[/bold white] [cyan]Cào Tồn Kho Thực Tế (Stock)[/cyan] (tồn kho theo size + hết hàng)\n'
            '[bold white]4.[/bold white] [cyan]Visual AI (DINOv3 Local)[/cyan] (tạo embedding ảnh trên GPU/CPU)\n'
            '[bold white]5.[/bold white] [green]Mở Giao Diện Web Dashboard[/green] (http://127.0.0.1:8787)\n'
            '[bold white]6.[/bold white] [yellow]Xem Trạng Thái Hệ Thống & File Kết Quả[/yellow]\n'
            '[bold white]0.[/bold white] Thoát',
            title='[bold cyan]SHEIN CAMOUCAT TOOLBOX[/bold cyan]',
            border_style='cyan',
        ))
        choice = Prompt.ask('Chọn chức năng', choices=['0', '1', '2', '3', '4', '5', '6'], default='5')

        if choice == '0':
            return 0
        if choice == '6':
            show_status()
            continue
        if choice == '5':
            from tool_web import start_web_server
            start_web_server(port=8787, open_browser=True)
            continue

        if choice == '1':
            d = cfg.get('listing', {})
            default_url = ''
            cats = crawl_cfg.get('categories') or []
            if cats:
                default_url = cats[0].get('url', '')
            url = Prompt.ask('URL danh mục / tìm kiếm (Enter để dùng URL trong crawl_config.json)', default=default_url)
            name = Prompt.ask('Tên nhóm / tiền tố file', default='shein_listing')
            max_pages = IntPrompt.ask('Số trang tối đa', default=int(d.get('max_pages', 20)))
            profile = IntPrompt.ask('Profile sử dụng (1..20)', default=int(d.get('profile', 2)))
            delay = float(Prompt.ask('Delay giữa các trang (giây)', default=str(d.get('delay', 2.5))))
            run_foreground('listing', {
                'url': url, 'name': name, 'max_pages': max_pages,
                'profile': profile, 'delay': delay, 'timestamp_output': True,
            })
        elif choice == '2':
            d = cfg.get('detail', {})
            mode = Prompt.ask('Chế độ (input = từ file ID/CSV riêng | enrich = cập nhật vào data_crawl.csv)', choices=['input', 'enrich'], default='input')
            params: dict = {'mode': mode}
            if mode == 'enrich':
                params['enrich_csv'] = Prompt.ask('Đường dẫn Master CSV', default=str(d.get('enrich_csv', 'data_crawl.csv')))
                params['workers'] = IntPrompt.ask('Số worker song song (1..20)', default=5)
                params['start_profile'] = IntPrompt.ask('Profile bắt đầu', default=6)
                params['refresh_after_days'] = IntPrompt.ask('Cào lại record cũ hơn N ngày (0 = không)', default=0)
            else:
                params['input'] = Prompt.ask('File danh sách ID (.txt / .csv)', default=str(d.get('input', 'config/product_ids.txt')))
                params['workers'] = IntPrompt.ask('Số worker song song (1..20)', default=1)
                params['start_profile'] = IntPrompt.ask('Profile bắt đầu', default=1)
            params['delay'] = float(Prompt.ask('Delay mỗi sản phẩm (giây)', default=str(d.get('delay', 2.5))))
            run_foreground('detail', params)
        elif choice == '3':
            d = cfg.get('stock', {})
            single_id = Prompt.ask('Test 1 goods_id lẻ (để trống nếu chạy cả file)', default='')
            params = {
                'single_id': single_id,
                'input': Prompt.ask('File danh sách ID', default=str(d.get('input', 'kbt_bridge_top3000_ids.csv'))) if not single_id else '',
                'profile': IntPrompt.ask('Profile sử dụng', default=int(d.get('profile', 6))),
                'output_file': Prompt.ask('Tên file output (không cần .csv)', default=str(d.get('output_file', 'shein_stock_live'))),
                'delay': float(Prompt.ask('Delay (giây)', default=str(d.get('delay', 3.5)))),
            }
            run_foreground('stock', params)
        elif choice == '4':
            d = cfg.get('visual', {})
            params = {
                'csv': Prompt.ask('File CSV cần chạy DINOv3', default=str(d.get('csv', 'data_crawl.csv'))),
                'workers': IntPrompt.ask('Số luồng tải ảnh', default=int(d.get('workers', 8))),
                'batch_size': IntPrompt.ask('Batch size model', default=int(d.get('batch_size', 16))),
                'device': Prompt.ask('Thiết bị (auto/cuda/cpu)', choices=['auto', 'cuda', 'cpu'], default='auto'),
                'force': Confirm.ask('Tính lại các dòng đã có embedding?', default=False),
            }
            run_foreground('visual', params)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description='SHEIN Camoucat Unified Tool CLI')
    sub = parser.add_subparsers(dest='command')

    sub.add_parser('menu', help='Open interactive terminal menu')
    sub.add_parser('status', help='Show system, profiles, and recent outputs')

    p_web = sub.add_parser('web', help='Start Local Web Dashboard UI')
    p_web.add_argument('--host', default='127.0.0.1')
    p_web.add_argument('--port', type=int, default=8787)
    p_web.add_argument('--no-browser', action='store_true')

    p_list = sub.add_parser('listing', help='Crawl category or search listing pages')
    p_list.add_argument('--url', default='')
    p_list.add_argument('--name', default='listing')
    p_list.add_argument('--profile', type=int, default=2)
    p_list.add_argument('--max-pages', type=int, default=20)
    p_list.add_argument('--delay', type=float, default=2.5)
    p_list.add_argument('--timeout', type=int, default=300)
    p_list.add_argument('--scroll-steps', type=int, default=8)
    p_list.add_argument('--output-dir', default='runs/crawl_results')
    p_list.add_argument('--output-file', default='')
    p_list.add_argument('--no-timestamp', action='store_true')
    p_list.add_argument('--with-details', action='store_true')

    p_det = sub.add_parser('detail', help='Crawl product details by ID or enrich master CSV')
    p_det.add_argument('--mode', choices=['input', 'enrich'], default='input')
    p_det.add_argument('--input', default='config/product_ids.txt')
    p_det.add_argument('--enrich-csv', default='data_crawl.csv')
    p_det.add_argument('--workers', type=int, default=1)
    p_det.add_argument('--start-profile', type=int, default=1)
    p_det.add_argument('--delay', type=float, default=2.5)
    p_det.add_argument('--timeout', type=int, default=300)
    p_det.add_argument('--refresh-after-days', type=int, default=0)
    p_det.add_argument('--limit', type=int, default=0)
    p_det.add_argument('--output-dir', default='runs/crawl_by_ids')
    p_det.add_argument('--output-file', default='')

    p_stk = sub.add_parser('stock', help='Crawl real-time stock and size availability')
    p_stk.add_argument('--input', default='kbt_bridge_top3000_ids.csv')
    p_stk.add_argument('--id', dest='single_id', default='')
    p_stk.add_argument('--profile', type=int, default=6)
    p_stk.add_argument('--delay', type=float, default=3.5)
    p_stk.add_argument('--timeout', type=int, default=300)
    p_stk.add_argument('--limit', type=int, default=0)
    p_stk.add_argument('--output-dir', default='runs/crawl_stock')
    p_stk.add_argument('--output-file', default='shein_stock_live')

    p_vis = sub.add_parser('visual', help='Run local DINOv3 visual embeddings')
    p_vis.add_argument('--csv', default='data_crawl.csv')
    p_vis.add_argument('--output-dir', default='runs/visual_ai')
    p_vis.add_argument('--workers', type=int, default=8)
    p_vis.add_argument('--batch-size', type=int, default=16)
    p_vis.add_argument('--timeout', type=int, default=20)
    p_vis.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p_vis.add_argument('--force', action='store_true')

    args = parser.parse_args()
    if not args.command or args.command == 'menu':
        return interactive_menu()
    if args.command == 'status':
        show_status()
        return 0
    if args.command == 'web':
        from tool_web import start_web_server
        start_web_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    params = vars(args).copy()
    cmd_name = params.pop('command')
    if cmd_name == 'listing':
        params['timestamp_output'] = not params.pop('no_timestamp', False)
    return run_foreground(cmd_name, params)


if __name__ == '__main__':
    raise SystemExit(main())
