import * as tf from '@tensorflow/tfjs';
import DataFrame from 'dflib'; // Assuming that DataFrame is implemented elsewhere

export class tfConverters {
  /**
   * Converts a DataFrame to a tf.Tensor.
   * @param dataFrame - The DataFrame to convert.
   * @returns A 2D tf.Tensor representing the DataFrame data.
   */
  static toTensor(dataFrame: DataFrame): tf.Tensor {
    const json = dataFrame.toJSON() as Array<Record<string, any>>;
    const values = json.map(row => dataFrame.columnNames().map(col => row[col]));
    // reject non-numeric payloads early (danfojs silently produced NaN tensors)
    values.forEach((row, r) =>
      row.forEach((v, c) => {
        if (typeof v !== 'number' && v !== null && v !== undefined) {
          throw new Error(
            `toTensor: non-numeric value at row ${r}, column "${dataFrame.columnNames()[c]}": ${String(v)}`
          );
        }
      })
    );
    const shape = [dataFrame.count(), dataFrame.columnNames().length];
    const flattenedValues = values
      .flat()
      .map((v) => (v === null || v === undefined ? NaN : v));
    return tf.tensor(flattenedValues, shape);
  }

  /**
   * Converts a tf.Tensor to a DataFrame.
   * @param tensor - The tf.Tensor to convert.
   * @param columns - Optional array of column names for the DataFrame.
   *                  Defaults to col1..colN (dflib inference style).
   * @returns A Promise that resolves to a DataFrame instance.
   */
  static async fromTensor(tensor: tf.Tensor, columns?: string[]): Promise<DataFrame> {
    const shape = tensor.shape;
    if (shape.length !== 2) {
      throw new Error('Only 2D tensors can be converted to a DataFrame');
    }

    const columnNames =
      columns ?? Array.from({ length: shape[1] }, (_, i) => `col${i + 1}`);
    if (columnNames.length !== shape[1]) {
      throw new Error(`Column count (${columnNames.length}) does not match tensor width (${shape[1]})`);
    }

    const values = tensor.arraySync() as number[][];
    const data = values.map(rowValues => {
      const row: Record<string, any> = {};
      columnNames.forEach((col, index) => {
        row[col] = rowValues[index];
      });
      return row;
    });
    return Promise.resolve(new DataFrame(data, columnNames));
  }

  /**
   * Converts a 3D tf.Tensor to an image Blob in PNG or JPG format.
   * @param tensor - A 3D tf.Tensor of shape [height, width, 3] (RGB).
   * @param format - Desired image format ('image/png' or 'image/jpeg').
   * @param quality - Optional quality setting for JPEG (0 to 1).
   * @returns A Promise that resolves to a Blob representing the image.
   */
  /**
   * Maps normalized RGB channel values ([0..1], packed as R,G,B triplets) to
   * an RGBA byte array (A = fully opaque). Pure function, unit-testable
   * without a canvas.
   */
  static tensorChannelsToRGBA(pixelData: ArrayLike<number>): Uint8ClampedArray<ArrayBuffer> {
    const expandedArray = [] as number[];
    for (let i = 0; i < pixelData.length; i += 3) {
      expandedArray.push(pixelData[i] * 255);     // R
      expandedArray.push(pixelData[i + 1] * 255); // G
      expandedArray.push(pixelData[i + 2] * 255); // B
      expandedArray.push(255);                    // A (fully opaque)
    }
    return new Uint8ClampedArray(expandedArray);
  }

  /**
   * Resizes a channel tensor to [height, width] and normalizes to [0..1]
   * (the shared webcam/sketch preprocessing step).
   */
  static resizeNormalized(tensor: tf.Tensor3D, size: [number, number]): tf.Tensor3D {
    return tf.image
      .resizeBilinear(tensor, [size[0], size[1]], true)
      .div(tf.scalar(255)) as tf.Tensor3D;
  }

  /**
   * Converts a 3- or 4-channel image tensor (values in [0..255]) to ImageData.
   */
  static async tensorToImageData(tensor: tf.Tensor3D): Promise<ImageData> {
    if (tensor.shape.length !== 3) {
      throw new Error('tensorToImageData requires a 3D image tensor');
    }
    const [height, width, channels] = tensor.shape;
    if (channels !== 3 && channels !== 4) {
      throw new Error('tensorToImageData requires 3 or 4 channels');
    }
    const pixels = (await tf.browser.toPixels(
      tensor
    )) as unknown as Uint8ClampedArray<ArrayBuffer>;
    if (channels === 4) {
      return new ImageData(pixels, width, height);
    }
    const rgba = new Uint8ClampedArray(height * width * 4);
    for (let i = 0, j = 0; i < pixels.length; i += 3) {
      rgba[j++] = pixels[i];
      rgba[j++] = pixels[i + 1];
      rgba[j++] = pixels[i + 2];
      rgba[j++] = 255;
    }
    return new ImageData(rgba, width, height);
  }

  static async toImageBlob(
    tensor: tf.Tensor3D,
    format: 'image/png' | 'image/jpeg' = 'image/png',
    quality?: number
  ): Promise<Blob> {
    if (tensor.shape.length !== 3 || tensor.shape[2] !== 3) {
      throw new Error('Tensor must have shape [height, width, 3] for RGB image');
    }

    const [height, width] = tensor.shape;
    const pixelData = await tensor.data();

    // input tensors carry normalized [0..1] channel values; scale exactly once
    const clampedArray = tfConverters.tensorChannelsToRGBA(pixelData);
    const imageData = new ImageData(clampedArray, width, height);

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Unable to get canvas context');

    ctx.putImageData(imageData, 0, 0);

    return new Promise((resolve) => {
      canvas.toBlob(
        (blob) => {
          if (!blob) throw new Error('Conversion to Blob failed');
          resolve(blob);
        },
        format,
        quality
      );
    });
  }

  /*
  /**
   * Converts an image Blob (PNG or JPG) to a 3D tf.Tensor.
   * @param blob - The image Blob to convert.
   * @returns A Promise that resolves to a 3D tf.Tensor of shape [height, width, 3].
   */
  static async fromImageBlob(blob: Blob, useRGBA: boolean = false): Promise<tf.Tensor3D> {
    const img = new Image();
    const url = URL.createObjectURL(blob);

    return new Promise<tf.Tensor3D>((resolve, reject) => {
      img.onload = () => {
        URL.revokeObjectURL(url); // Cleanup object URL

        const { width, height } = img;
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");

        if (!ctx) {
          reject(new Error("Unable to get canvas context"));
          return;
        }

        ctx.drawImage(img, 0, 0);
        const imageData = ctx.getImageData(0, 0, width, height);
        const pixels = imageData.data;

        const numChannels = useRGBA ? 4 : 3;
        const data = new Float32Array((pixels.length / 4) * numChannels);

        let j = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          data[j++] = pixels[i] / 255;     // R
          data[j++] = pixels[i + 1] / 255; // G
          data[j++] = pixels[i + 2] / 255; // B
          if (useRGBA) {
            data[j++] = pixels[i + 3] / 255; // A (optional)
          }
        }

        try {
          const tensor = tf.tensor3d(data, [height, width, numChannels]);
          resolve(tensor);
        } catch (error) {
          reject(error);
        }
      };

      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Image loading failed"));
      };

      img.src = url;
    });
  }

}
