# Table 9 · Spectral NFST · S1

Chép hai thư mục code và results vào thư mục gốc của dự án Spectral-NFST đang có sẵn code/cpai và data. Nếu đã có thư mục table9_s1, giữ lại kết quả mới của bạn và tránh giải nén đè.

## Chạy từ thư mục gốc dự án bằng PowerShell trên Windows

    python -B .\code\table9_s1\run.py --check
    python -B .\code\table9_s1\run.py

Lệnh đầu kiểm tra SVD trên hai ma trận nhỏ, kiểm tra dữ liệu đầu vào của ba seed và xuất lại bảng. Lệnh thứ hai chạy lần lượt ToN-IoT seed 42, 43 và 44. Có thể dùng --seeds 42 để chạy một seed. Chạy lại lệnh thứ hai để tiếp tục sau khi ngắt. Mỗi seed hoàn tất có một file *_full.json và được bỏ qua ở lần chạy sau. Seed bị ngắt giữa chừng sẽ chạy lại từ đầu. Đóng CSV trong Excel trước khi chạy để Python có thể cập nhật file. Cần tối thiểu 25 GB trống trên ổ chứa dự án theo kiểm tra trong mã.

Môi trường đã kiểm tra trên máy này dùng Python 3.10, NumPy 1.26.4, SciPy 1.15.3 với OpenBLAS, scikit-learn 1.0.2 và threadpoolctl 3.6.0. Dùng môi trường Python của dự án. Mã tận dụng các tệp NPZ trên máy nếu còn, nếu thiếu sẽ tạo lại dữ liệu từ dự án và đối chiếu SHA-256 của X, y, T, z. Gói không chứa bộ dữ liệu gốc.

## Kết quả

- results/table9_s1/Table9_S1_by_seed.csv có 24 dòng dữ liệu và các điểm test macro-F1 theo phần trăm.
- results/table9_s1/Table9_S1.tex là bảng trung bình theo ba seed. Dùng gói booktabs trong LaTeX. Dấu -- chỉ giá trị chưa có đủ ba seed.
- results/table9_s1/runs chứa thông số và các log JSON. Các log Cholesky trong grouping là log trung gian. Với IoTID20 và Edge-IIoTset, bảng dùng *_full.json. Với ToN-IoT, kết quả Cholesky không khớp MaxST của Table 7 nên ba phương pháp còn lại được để trống cho tới khi có kết quả SVD đối chiếu thành công. Với năm bộ còn lại, bảng dùng log Cholesky có MaxST khớp Table 7 theo từng seed. MaxST luôn lấy từ Table 7. So khớp MaxST không chứng minh hai cách giải cho kết quả giống nhau ở mọi phương pháp.
- code/table9_s1/original giữ mã nguồn cũ với đường dẫn cũ để đối chiếu. Chạy code/table9_s1/run.py trong dự án. File table9.py tổng hợp lại kết quả, mapped.py hỗ trợ SVD trên đĩa.

ToN-IoT dùng q=2 cho Random, k-means và MaxST, q=1 cho None, gamma=0.00124, l05_exponential_kernel, QuantileTransformer, poly=-1. Mỗi seed có 13.836 mẫu huấn luyện và 3.621 mẫu kiểm thử. Mã dừng nếu macro-F1 MaxST khác mốc Table 7 từ 1e-9 điểm phần trăm trở lên.
