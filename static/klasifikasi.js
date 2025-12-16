// Ambil elemen DOM
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage = document.getElementById('previewImage');
const fileName = document.getElementById('fileName');

// Click to upload
uploadArea.addEventListener('click', () => {
  fileInput.click();
});

// File input change
fileInput.addEventListener('change', handleFileSelect);

// Drag and drop events
uploadArea.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
  uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadArea.classList.remove('dragover');
  
  const files = e.dataTransfer.files;
  if (files.length > 0) {
    fileInput.files = files;
    handleFileSelect();
  }
});

// Handle file selection
function handleFileSelect() {
  const file = fileInput.files[0];
  if (file) {
    // Validate file type
    if (!file.type.match('image.*')) {
      alert('Mohon upload file gambar (JPG, PNG, JPEG)');
      fileInput.value = '';
      return;
    }

    // Validate file size (5MB)
    if (file.size > 5 * 1024 * 1024) {
      alert('Ukuran file maksimal 5MB');
      fileInput.value = '';
      return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      fileName.textContent = `📄 ${file.name}`;
      uploadArea.style.display = 'none';
      previewContainer.style.display = 'block';
    };
    reader.readAsDataURL(file);
  }
}

// Reset upload
function resetUpload() {
  fileInput.value = '';
  uploadArea.style.display = 'block';
  previewContainer.style.display = 'none';
  previewImage.src = '';
  fileName.textContent = '';
}

// Optional: Show loading state saat submit
document.getElementById('uploadForm').addEventListener('submit', function(e) {
  const submitBtn = this.querySelector('.btn-utama');
  submitBtn.disabled = true;
  submitBtn.textContent = 'Menganalisis...';
});