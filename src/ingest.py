from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from pathlib import Path # Dùng cho `Path` để xử lý đường dẫn một cách dễ dàng và hiệu quả hơn.

BASE_DIR = Path(__file__).resolve().parent.parent # `BASE_DIR` được thiết lập để trỏ đến thư mục gốc của dự án, giúp dễ dàng quản lý các tệp và thư mục con như `data/pdf` và `db`.

PDF_PATH = BASE_DIR / "data/pdf"
DB_PATH = BASE_DIR / "db"

def ingest():
    documents = []  # Tạo một danh sách rỗng để lưu trữ các tài liệu đã được tải lên từ các tệp PDF. Mỗi tài liệu sẽ được đại diện dưới dạng một đối tượng có thể chứa nội dung văn bản và các siêu dữ liệu liên quan.

    for file in PDF_PATH.glob("*.pdf"): # Sử dụng `glob("*.pdf")` để tìm tất cả các tệp có phần mở rộng `.pdf` trong thư mục `PDF_PATH`. Vòng lặp sẽ lặp qua từng tệp PDF được tìm thấy và thực hiện các bước tiếp theo để tải và xử lý chúng.
        print(f"📄 Loading {file}") # In ra thông báo khi đang tải một tệp PDF
        loader = PyPDFLoader(str(file)) # Tạo một đối tượng `PyPDFLoader` để tải nội dung của tệp PDF. Đối tượng này sẽ đọc tệp PDF và trích xuất văn bản từ nó, sau đó lưu trữ văn bản đã trích xuất vào danh sách `documents`. Việc sử dụng `str(file)` đảm bảo rằng đường dẫn tệp được chuyển đổi thành chuỗi, phù hợp với yêu cầu của `PyPDFLoader`.
        documents.extend(loader.load()) # Sử dụng `extend()` để thêm tất cả các tài liệu đã được tải từ tệp PDF vào danh sách `documents`. Phương thức `load()` của `PyPDFLoader` trả về một danh sách các tài liệu, và `extend()` sẽ thêm tất cả các phần tử của danh sách này vào danh sách `documents` mà không tạo ra một danh sách con mới. Điều này giúp duy trì một danh sách phẳng chứa tất cả các tài liệu từ tất cả các tệp PDF đã được xử lý.

    # Sau khi tất cả các tài liệu đã được tải vào danh sách `documents`, bước tiếp theo là chia nhỏ các tài liệu này thành các đoạn văn bản nhỏ hơn để dễ dàng xử lý và lưu trữ trong cơ sở dữ liệu vector. Việc chia nhỏ này giúp cải thiện hiệu suất tìm kiếm và truy vấn sau này, đặc biệt khi làm việc với các tài liệu dài hoặc phức tạp.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, # `chunk_size=800` chỉ định rằng mỗi đoạn văn bản được chia nhỏ sẽ có độ dài tối đa là 800 ký tự. Điều này giúp đảm bảo rằng các đoạn văn bản không quá dài, giúp cải thiện hiệu suất tìm kiếm và truy vấn sau này.
        chunk_overlap=100 # `chunk_overlap=100` chỉ định rằng các đoạn văn bản được chia nhỏ sẽ có phần chồng lấn nhau, giúp duy trì ngữ cảnh khi chia nhỏ tài liệu.
    )

    chunks = splitter.split_documents(documents) # Sử dụng phương thức `split_documents()` của `RecursiveCharacterTextSplitter` để chia nhỏ các tài liệu đã được tải vào danh sách `documents` thành các đoạn văn bản nhỏ hơn dựa trên cấu hình đã thiết lập. Kết quả là một danh sách `chunks` chứa các đoạn văn bản đã được chia nhỏ, sẵn sàng để được nhúng và lưu trữ trong cơ sở dữ liệu vector.

    print(f"🔹 Total chunks: {len(chunks)}") # In ra thông báo về tổng số đoạn văn bản đã được chia nhỏ

    # Tiếp theo, chúng ta sẽ tạo các embedding cho các đoạn văn bản đã được chia nhỏ. Embedding là một cách để biểu diễn văn bản dưới dạng các vector số, giúp máy tính có thể hiểu và xử lý ngữ nghĩa của văn bản một cách hiệu quả hơn. Chúng ta sẽ sử dụng mô hình "BAAI/bge-small-en" từ Hugging Face để tạo các embedding cho các đoạn văn bản này.
    embeddings = HuggingFaceEmbeddings( 
        model_name="BAAI/bge-small-en" # Chỉ định tên của mô hình embedding mà chúng ta muốn sử dụng để tạo các vector embedding cho các đoạn văn bản. Mô hình "BAAI/bge-small-en" là một mô hình nhỏ gọn được thiết kế để tạo các embedding hiệu quả cho văn bản tiếng Anh, giúp cải thiện hiệu suất và độ chính xác khi lưu trữ và truy vấn trong cơ sở dữ liệu vector.
    )    

    # Cuối cùng, chúng ta sẽ tạo một cơ sở dữ liệu vector sử dụng Chroma để lưu trữ các đoạn văn bản đã được chia nhỏ cùng với các embedding tương ứng. Cơ sở dữ liệu này sẽ được lưu trữ tại đường dẫn `DB_PATH`, và chúng ta sẽ sử dụng phương thức `persist()` để đảm bảo rằng dữ liệu được lưu trữ một cách bền vững trên đĩa.
    db = Chroma.from_documents( 
        chunks,
        embedding=embeddings,
        persist_directory=str(DB_PATH)
    )

    db.persist() # Gọi phương thức `persist()` để lưu trữ cơ sở dữ liệu vector đã được tạo ra trên đĩa. Điều này đảm bảo rằng dữ liệu sẽ không bị mất khi chương trình kết thúc và có thể được truy cập lại trong tương lai khi cần thiết.
    print("✅ Done ingest!")

if __name__ == "__main__":
    ingest()
