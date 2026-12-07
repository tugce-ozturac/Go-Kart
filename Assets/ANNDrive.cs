
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Globalization;
using UnityEngine;

public class ANNDrive : MonoBehaviour
{
    private ANN ann;

    public int epochs = 500;
    public float speed = 25f;
    public float rotationSpeed = 100f;

    public bool loadFromFile = false;
    public bool driveAfterTraining = false;

    private bool trainingDone = false;

    private float trainingProgress = 0f;
    private double lastMSE = 0f;

    private string dataPath;
    private string weightsPath;

    private const string Header = "ANN_GO_KART_V2";

    void Start()
    {
        ann = new ANN(5, 2, 1, 10, 0.1);

        string directory = Path.Combine(
            Application.persistentDataPath,
            "TrainingData"
        );

        Directory.CreateDirectory(directory);

        dataPath = Path.Combine(
            directory,
            "trainingData_v2.csv"
        );

        weightsPath = Path.Combine(
            directory,
            "weights_v2.txt"
        );

        if (loadFromFile)
        {
            LoadWeightsFromFile();
        }
        else
        {
            StartCoroutine(LoadTrainingSet());
        }
    }

    void FixedUpdate()
    {
        if (!trainingDone)
            return;

        float[] sensorValues = KartSensors.Read(transform);

        List<double> inputs = new List<double>();

        foreach (float value in sensorValues)
            inputs.Add(value);

        List<double> outputs = ann.CalcOutput(
            inputs,
            new List<double> { 0, 0 }
        );

        if (outputs.Count != 2 ||
            double.IsNaN(outputs[0]) ||
            double.IsNaN(outputs[1]) ||
            double.IsInfinity(outputs[0]) ||
            double.IsInfinity(outputs[1]))
        {
            return;
        }

        float throttle = Mathf.Clamp(
            (float)outputs[0], -1f, 1f
        );

        float steer = Mathf.Clamp(
            (float)outputs[1], -1f, 1f
        );

        KartSensors.Move(
            transform,
            throttle,
            steer,
            speed,
            rotationSpeed
        );
    }

    IEnumerator LoadTrainingSet()
    {
        if (!File.Exists(dataPath))
        {
            Debug.LogError("Eğitim CSV dosyası bulunamadı: " + dataPath);
            yield break;
        }

        string[] lines = File.ReadAllLines(dataPath);

        List<Sample> samples = new List<Sample>();

        for (int i = 1; i < lines.Length; i++)
        {
            string[] values = lines[i].Split(',');

            if (values.Length != 7)
                continue;

            double[] row = new double[7];

            bool valid = true;

            for (int j = 0; j < 7; j++)
            {
                if (!double.TryParse(
                    values[j],
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out row[j]))
                {
                    valid = false;
                    break;
                }
            }

            if (!valid)
                continue;

            Sample sample = new Sample();

            sample.x = new List<double>
            {
                row[0], row[1], row[2], row[3], row[4]
            };

            sample.y = new List<double>
            {
                row[5], row[6]
            };

            samples.Add(sample);
        }

        if (samples.Count == 0)
        {
            Debug.LogError("Geçerli eğitim verisi bulunamadı.");
            yield break;
        }

        Debug.Log("Eğitim örneği: " + samples.Count);

        List<double> bestWeights = new List<double>();
        double bestMSE = double.PositiveInfinity;

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            for (int i = samples.Count - 1; i > 0; i--)
            {
                int j = UnityEngine.Random.Range(0, i + 1);

                Sample temp = samples[i];
                samples[i] = samples[j];
                samples[j] = temp;
            }

            foreach (Sample sample in samples)
            {
                ann.Train(sample.x, sample.y);
            }

            double sum = 0;

            foreach (Sample sample in samples)
            {
                List<double> prediction = ann.CalcOutput(
                    sample.x,
                    new List<double> { 0, 0 }
                );

                for (int j = 0; j < 2; j++)
                {
                    double error = sample.y[j] - prediction[j];
                    sum += error * error;
                }
            }

            double mse = sum / (2.0 * samples.Count);

            if (!double.IsNaN(mse) &&
                !double.IsInfinity(mse) &&
                mse < bestMSE)
            {
                bestMSE = mse;
                bestWeights = ann.PrintWeights().Split(',')
                    .Length > 0
                    ? GetWeights()
                    : new List<double>();
            }

            trainingProgress = (float)(epoch + 1) / epochs;

            if (epoch % 10 == 0)
            {
                lastMSE = mse;
                Debug.Log(
                    "Epoch: " + (epoch + 1) +
                    " MSE: " + mse
                );
            }

            yield return null;
        }

        if (bestWeights.Count == 0)
        {
            Debug.LogError("ANN eğitimi başarısız.");
            yield break;
        }

        ann.LoadWeights(string.Join(",",
            bestWeights.ConvertAll(
                x => x.ToString("R", CultureInfo.InvariantCulture)
            )
        ));

        File.WriteAllLines(
            weightsPath,
            new string[]
            {
                Header,
                ann.PrintWeights()
            }
        );

        Debug.Log("Eğitim tamamlandı. MSE: " + bestMSE);
        Debug.Log("Ağırlıklar kaydedildi: " + weightsPath);

        trainingDone = driveAfterTraining;
    }

    List<double> GetWeights()
    {
        string[] values = ann.PrintWeights().Split(',');

        List<double> result = new List<double>();

        foreach (string value in values)
        {
            if (value == "")
                continue;

            result.Add(double.Parse(
                value,
                CultureInfo.InvariantCulture
            ));
        }

        return result;
    }

    void LoadWeightsFromFile()
    {
        if (!File.Exists(weightsPath))
        {
            Debug.LogError("Ağırlık dosyası bulunamadı: " + weightsPath);
            return;
        }

        string[] lines = File.ReadAllLines(weightsPath);

        if (lines.Length != 2 || lines[0] != Header)
        {
            Debug.LogError("Ağırlık dosyası uyumsuz.");
            return;
        }

        try
        {
            ann.LoadWeights(lines[1]);
            trainingDone = true;

            Debug.Log("ANN ağırlıkları yüklendi.");
        }
        catch (Exception e)
        {
            Debug.LogError("Ağırlık yükleme hatası: " + e.Message);
        }
    }

    void OnGUI()
    {
        GUI.Label(new Rect(25, 25, 300, 25),
            "Training: %" + (trainingProgress * 100).ToString("F1"));

        GUI.Label(new Rect(25, 50, 300, 25),
            "MSE: " + lastMSE.ToString("F6"));
    }

    class Sample
    {
        public List<double> x;
        public List<double> y;
    }
}
