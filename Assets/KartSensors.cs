
using UnityEngine;

public static class KartSensors
{
    public static float visibleDistance = 50f;

    public static float[] Read(Transform kart)
    {
        Vector3 f = kart.forward;
        Vector3 r = kart.right;

        Vector3[] directions =
        {
            f,
            r,
            -r,
            (f + r).normalized,
            (f - r).normalized
        };

        float[] distances = new float[5];

        for (int i = 0; i < directions.Length; i++)
        {
            Debug.DrawRay(
                kart.position,
                directions[i] * visibleDistance,
                Color.red
            );

            RaycastHit hit;

            if (Physics.Raycast(
                kart.position,
                directions[i],
                out hit,
                visibleDistance))
            {
                distances[i] = 1f -
                    Mathf.Round(hit.distance / visibleDistance * 2f) / 2f;
            }
            else
            {
                distances[i] = 0f;
            }
        }

        return distances;
    }

    public static void Move(
        Transform kart,
        float throttle,
        float steer,
        float speed,
        float rotationSpeed)
    {
        float translation = throttle * speed * Time.fixedDeltaTime;
        float rotation = steer * rotationSpeed * Time.fixedDeltaTime;

        kart.Translate(0f, 0f, translation);
        kart.Rotate(0f, rotation, 0f);
    }
}
