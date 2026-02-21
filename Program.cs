using System.Text.Json.Serialization;

var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

app.UseDefaultFiles(); // serve wwwroot/index.html
app.UseStaticFiles();

// Dataset OR: (x1,x2) -> y
var data = new (double x1, double x2, int y)[]
{
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 1),
};

// Endpoint: allena e ritorna la lista delle epoche (pesi, bias, accuratezza)
app.MapGet("/api/train", (int epochs, double lr) =>
{
    epochs = Math.Clamp(epochs, 1, 200);
    lr = (lr <= 0 || lr > 5) ? 0.2 : lr;

    // Pesi iniziali piccoli (scelti fissi per semplicità/ripetibilità)
    double w1 = -0.3, w2 = 0.1, b = 0.0;

    static int Step(double z) => z >= 0 ? 1 : 0;

    var history = new List<EpochState>();

    for (int e = 1; e <= epochs; e++)
    {
        int errors = 0;

        foreach (var (x1, x2, y) in data)
        {
            // z = w1*x1 + w2*x2 + b
            // (lettura “per esteso”: z uguale w uno per x uno più w due per x due più bias)
            double z = w1 * x1 + w2 * x2 + b;
            int pred = Step(z);
            int err = y - pred;

            if (err != 0) errors++;

            // Aggiornamento percettrone:
            // w = w + lr * err * x
            // b = b + lr * err
            w1 += lr * err * x1;
            w2 += lr * err * x2;
            b  += lr * err;
        }

        double acc = 1.0 - errors / (double)data.Length;

        Console.WriteLine($"Epoca {e:000} | w1={w1,6:0.000} w2={w2,6:0.000} b={b,6:0.000} | errors={errors} acc={acc:0.00}");

        history.Add(new EpochState(e, w1, w2, b, errors, acc));

        // Stop anticipato quando il modello converge.
        if (errors == 0) break;
    }

    return Results.Ok(new TrainResponse(history, data.Select(d => new Point(d.x1, d.x2, d.y)).ToArray()));
});

app.Run();

public record Point(double x1, double x2, int y);

public record EpochState(int epoch, double w1, double w2, double b, int errors, double acc);

public record TrainResponse(List<EpochState> history, Point[] data);
