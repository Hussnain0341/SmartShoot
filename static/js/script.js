// Handle image upload and display it
function handleImageUpload(inputElement, uploadAreaId, removeButtonId) {
    const uploadArea = document.getElementById(uploadAreaId);
    const file = inputElement.files[0];

    if (file) {
        const reader = new FileReader();
        reader.onload = function (e) {
            uploadArea.style.backgroundImage = `url(${e.target.result})`;
            uploadArea.style.backgroundSize = 'contain'; // Changed to 'contain' for better fitting
            uploadArea.style.backgroundRepeat = 'no-repeat'; // Prevent image repetition
            uploadArea.style.backgroundPosition = 'center';
            document.getElementById(removeButtonId).style.display = 'block';
        };
        reader.readAsDataURL(file);
    }
}

// Handle gallery image selection
function handleGalleryImageClick(uploadAreaId, imageUrl) {
    const uploadArea = document.getElementById(uploadAreaId);
    uploadArea.style.backgroundImage = `url(${imageUrl})`;
    uploadArea.style.backgroundSize = 'contain'; // Changed to 'contain' for better fitting
    uploadArea.style.backgroundRepeat = 'no-repeat'; // Prevent image repetition
    uploadArea.style.backgroundPosition = 'center';
    const removeButton = uploadAreaId === 'human-upload-area' ? 'remove-human-image' : 'remove-garment-image';
    document.getElementById(removeButton).style.display = 'block';
}

// Remove uploaded image
function removeImage(uploadAreaId, removeButtonId) {
    const uploadArea = document.getElementById(uploadAreaId);
    uploadArea.style.backgroundImage = '';
    document.getElementById(removeButtonId).style.display = 'none';
}

// Add event listeners for file inputs
document.getElementById('human-image-upload').addEventListener('change', function () {
    handleImageUpload(this, 'human-upload-area', 'remove-human-image');
});

document.getElementById('garment-image-upload').addEventListener('change', function () {
    handleImageUpload(this, 'garment-upload-area', 'remove-garment-image');
});

// Add event listeners for remove buttons
document.getElementById('remove-human-image').addEventListener('click', function () {
    removeImage('human-upload-area', 'remove-human-image');
});

document.getElementById('remove-garment-image').addEventListener('click', function () {
    removeImage('garment-upload-area', 'remove-garment-image');
});
