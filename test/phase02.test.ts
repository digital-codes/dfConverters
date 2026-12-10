import * as tf from '@tensorflow/tfjs';
import { tfConverters } from '../src/DfConverters';
import DataFrame from 'dflib';

beforeAll(async () => {
  await tf.setBackend('cpu');
});

afterEach(() => {
  tf.disposeVariables();
});

describe('dfConverters phase 02', () => {
  describe('tensor round-trip', () => {
    it('round-trips DataFrame values and column names', async () => {
      const df = new DataFrame([
        { x: 1, y: 4 },
        { x: 2, y: 5 },
        { x: 3, y: 6 },
      ]);
      const tensor = tfConverters.toTensor(df);
      const back = await tfConverters.fromTensor(tensor, ['x', 'y']);
      expect(back.columnNames()).toEqual(['x', 'y']);
      expect(back.toJSON()).toEqual([
        { x: 1, y: 4 },
        { x: 2, y: 5 },
        { x: 3, y: 6 },
      ]);
    });

    it('defaults columns to col1..colN when omitted', async () => {
      const tensor = tf.tensor([[1, 2], [3, 4]]);
      const df = await tfConverters.fromTensor(tensor);
      expect(df.columnNames()).toEqual(['col1', 'col2']);
      expect(df.toJSON()).toEqual([
        { col1: 1, col2: 2 },
        { col1: 3, col2: 4 },
      ]);
    });

    it('rejects mismatched column counts', async () => {
      const tensor = tf.tensor([[1, 2]]);
      await expect(tfConverters.fromTensor(tensor, ['a', 'b', 'c'])).rejects.toThrow(/does not match/);
    });
  });

  describe('numeric guard', () => {
    it('throws on non-numeric cells with a precise location', () => {
      const df = new DataFrame([
        { a: 1, name: 'Berlin' },
        { a: 2, name: 'Bonn' },
      ]);
      expect(() => tfConverters.toTensor(df)).toThrow(/non-numeric value at row 0, column "name"/);
    });

    it('accepts null cells as missing values', () => {
      const df = new DataFrame([{ a: 1, b: null }, { a: 2, b: 4 }]);
      const t = tfConverters.toTensor(df);
      expect(Number.isNaN(t.arraySync()[0][1])).toBe(true);
      expect(t.arraySync()[1][1]).toBe(4);
    });
  });

  describe('image channel mapping', () => {
    it('scales normalized channels exactly once to RGBA bytes', () => {
      const rgba = tfConverters.tensorChannelsToRGBA(new Float32Array([1, 0, 0, 0, 0.5, 1]));
      expect(Array.from(rgba)).toEqual([255, 0, 0, 255, 0, 128, 255, 255]);
    });

    it('maps a full red image tensor to an opaque red image', async () => {
      const tensor = tf.tensor3d([1, 0, 0], [1, 1, 3]);
      const pixelData = await tensor.data();
      const rgba = tfConverters.tensorChannelsToRGBA(pixelData);
      expect(Array.from(rgba)).toEqual([255, 0, 0, 255]);
    });
  });
});
