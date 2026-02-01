document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewContainer = document.getElementById('previewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const removeImage = document.getElementById('removeImage');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const uploadForm = document.getElementById('uploadForm');

    // File input change handler
    fileInput.addEventListener('change', function(e) {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag and drop functionality
    uploadArea.addEventListener('dragover', function(e) {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', function() {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', function(e) {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            // Set the file to the input
            fileInput.files = files;
            handleFile(files[0]);
        }
    });

    // Click on upload area triggers file input
    uploadArea.addEventListener('click', function() {
        fileInput.click();
    });

    // Remove image functionality
    removeImage.addEventListener('click', function(e) {
        e.stopPropagation();
        resetUpload();
    });

    function handleFile(file) {
        // Validate file type
        if (!file.type.match('image.*')) {
            showError('Please select an image file (JPG, PNG, JPEG)');
            return;
        }

        // Validate file size (16MB)
        if (file.size > 16 * 1024 * 1024) {
            showError('File size too large. Please select an image under 16MB.');
            return;
        }

        const reader = new FileReader();
        
        reader.onload = function(e) {
            imagePreview.src = e.target.result;
            previewContainer.style.display = 'block';
            analyzeBtn.disabled = false;
            
            // Add pulse animation to analyze button
            analyzeBtn.classList.add('pulse');
            
            // Update file input label
            updateFileLabel(file.name);
        };
        
        reader.onerror = function() {
            showError('Error reading file. Please try again.');
        };
        
        reader.readAsDataURL(file);
    }

    function resetUpload() {
        fileInput.value = '';
        previewContainer.style.display = 'none';
        analyzeBtn.disabled = true;
        analyzeBtn.classList.remove('pulse');
        resetFileLabel();
    }

    function updateFileLabel(filename) {
        // You can update a label to show the selected filename
        const label = document.querySelector('.form-text');
        if (label) {
            label.textContent = `Selected: ${filename}`;
            label.style.color = '#51cf66';
        }
    }

    function resetFileLabel() {
        const label = document.querySelector('.form-text');
        if (label) {
            label.textContent = 'Choose an image file from your device';
            label.style.color = 'rgba(255, 255, 255, 0.5)';
        }
    }

    function showError(message) {
        // Create error message
        const errorDiv = document.createElement('div');
        errorDiv.className = 'alert alert-danger mt-3';
        errorDiv.innerHTML = `
            <i class="fas fa-exclamation-triangle me-2"></i>
            ${message}
        `;
        
        // Add to form
        uploadForm.appendChild(errorDiv);
        
        // Remove after 5 seconds
        setTimeout(() => {
            errorDiv.remove();
        }, 5000);
    }

    // Form submission with enhanced loading state
    uploadForm.addEventListener('submit', function(e) {
        if (fileInput.files.length === 0) {
            e.preventDefault();
            showError('Please select an image file first.');
            return;
        }
        
        // Show enhanced loading state
        const originalText = analyzeBtn.innerHTML;
        analyzeBtn.innerHTML = `
            <div class="loading-spinner me-2"></div>
            <span>Analyzing Image...</span>
        `;
        analyzeBtn.disabled = true;
        
        // Add processing animation
        analyzeBtn.classList.add('processing');
        
        // Revert button after 10 seconds (safety timeout)
        setTimeout(() => {
            analyzeBtn.innerHTML = originalText;
            analyzeBtn.disabled = false;
            analyzeBtn.classList.remove('processing');
        }, 10000);
    });

    // Add some visual feedback when hovering over upload area
    uploadArea.addEventListener('mouseenter', function() {
        this.style.transform = 'translateY(-2px)';
    });

    uploadArea.addEventListener('mouseleave', function() {
        if (!this.classList.contains('dragover')) {
            this.style.transform = 'translateY(0)';
        }
    });
});

// Add CSS for processing state
const style = document.createElement('style');
style.textContent = `
    .btn-analysis.processing {
        background: linear-gradient(45deg, #666, #999) !important;
        cursor: not-allowed;
    }
    
    .alert-danger {
        background: rgba(220, 53, 69, 0.2);
        border: 1px solid rgba(220, 53, 69, 0.5);
        color: #ff6b6b;
        border-radius: 10px;
        padding: 15px;
        backdrop-filter: blur(10px);
    }
`;
document.head.appendChild(style);