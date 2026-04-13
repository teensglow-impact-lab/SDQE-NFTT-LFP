import os
import subprocess
import time

def generate_pdf_automated():
    # 文件路径
    html_file = os.path.abspath(r"research_output\reports\ELECTROLYTE_LAB_MANUAL_V26_REPORT.html")
    pdf_file = os.path.abspath(r"research_output\reports\LFP_Electrolyte_Lab_Manual_v26.pdf")
    
    print(f"[*] 正在尝试将 HTML 转换为 PDF...")
    print(f"源文件: {html_file}")
    
    # Windows 下 Edge 浏览器的典型路径
    edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
    ]
    
    browser_exe = None
    for path in edge_paths:
        if os.path.exists(path):
            browser_exe = path
            break
            
    if not browser_exe:
        print("[!] 错误: 未能在系统中找到 Edge 或 Chrome 浏览器。请手动打印 HTML。")
        return

    print(f"[*] 找到浏览器核心: {browser_exe}")
    
    # 执行静默打印命令
    # --headless: 不打开窗口
    # --print-to-pdf: 直接输出为 PDF
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        f"--print-to-pdf={pdf_file}",
        html_file
    ]
    
    try:
        subprocess.run(cmd, check=True)
        time.sleep(2) # 等待文件写入完成
        if os.path.exists(pdf_file):
            print(f"[+] 转换成功! PDF 已生成至: {pdf_file}")
        else:
            print("[!] 转换失败: 浏览器执行了但文件未生成。")
    except Exception as e:
        print(f"[!] 执行转换脚本时出错: {e}")

if __name__ == "__main__":
    generate_pdf_automated()
