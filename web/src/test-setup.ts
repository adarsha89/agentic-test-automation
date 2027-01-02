import '@testing-library/jest-dom/vitest';

// jsdom has no Blob.text(); every browser does
if (!Blob.prototype.text)
  Blob.prototype.text = function (this: Blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = () => reject(new Error('unreadable'));
      reader.readAsText(this);
    });
  };
