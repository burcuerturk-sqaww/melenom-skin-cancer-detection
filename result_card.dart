// lib/widgets/result_card.dart

import 'package:flutter/material.dart';
import 'package:flutter_animate/flutter_animate.dart';
import 'package:google_fonts/google_fonts.dart';
import '../services/prediction_service.dart';

class ResultCard extends StatelessWidget {
  final PredictionResult result;

  const ResultCard({super.key, required this.result});

  @override
  Widget build(BuildContext context) {
    final isMelanoma  = result.isMelanoma;
    final color       = isMelanoma ? const Color(0xFFD32F2F) : const Color(0xFF2E7D32);
    final lightColor  = isMelanoma ? const Color(0xFFFFEBEE) : const Color(0xFFE8F5E9);
    final icon        = isMelanoma ? Icons.warning_amber_rounded : Icons.check_circle_outline_rounded;

    return Card(
      elevation: 8,
      shadowColor: color.withOpacity(0.3),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      child: Container(
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(24),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [Colors.white, lightColor],
          ),
        ),
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // ─── Başlık Satırı ───────────────────────────────────────────
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: lightColor,
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: color.withOpacity(0.3)),
                  ),
                  child: Icon(icon, color: color, size: 32),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Tanı Sonucu',
                        style: GoogleFonts.inter(
                          fontSize: 13,
                          color: Colors.grey[600],
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        result.className.toUpperCase(),
                        style: GoogleFonts.inter(
                          fontSize: 22,
                          fontWeight: FontWeight.w800,
                          color: color,
                          letterSpacing: 1.2,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ).animate().fadeIn(duration: 400.ms).slideY(begin: -0.2),

            const SizedBox(height: 24),

            // ─── Güven Çubuğu ─────────────────────────────────────────────
            Text(
              'Güven Skoru',
              style: GoogleFonts.inter(
                fontSize: 13,
                color: Colors.grey[600],
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: 8),
            _ConfidenceBar(value: result.confidence / 100, color: color),
            const SizedBox(height: 6),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(
                  '${result.confidence.toStringAsFixed(1)}%',
                  style: GoogleFonts.inter(
                    fontSize: 20,
                    fontWeight: FontWeight.w700,
                    color: color,
                  ),
                ),
                Text(
                  '${result.inferenceMs.toStringAsFixed(0)} ms',
                  style: GoogleFonts.inter(
                    fontSize: 12,
                    color: Colors.grey[400],
                  ),
                ),
              ],
            ),

            const SizedBox(height: 20),
            const Divider(),
            const SizedBox(height: 16),

            // ─── Tüm Sınıf Olasılıkları ───────────────────────────────────
            ...result.probabilities.entries.map(
              (e) => _ProbabilityRow(
                label: e.key,
                value: e.value,
                isSelected: e.key == result.className,
                color: color,
              ),
            ),

            const SizedBox(height: 20),

            // ─── Uyarı Metni ──────────────────────────────────────────────
            _WarningBanner(isMelanoma: isMelanoma, color: color),
          ],
        ),
      ),
    ).animate().fadeIn(duration: 500.ms, delay: 100.ms).scale(begin: const Offset(0.95, 0.95));
  }
}

// ─── Güven Çubuğu ──────────────────────────────────────────────────────────────
class _ConfidenceBar extends StatelessWidget {
  final double value;   // 0-1
  final Color color;

  const _ConfidenceBar({required this.value, required this.color});

  @override
  Widget build(BuildContext context) {
    return TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: value),
      duration: const Duration(milliseconds: 800),
      curve: Curves.easeOutCubic,
      builder: (_, v, __) {
        return ClipRRect(
          borderRadius: BorderRadius.circular(8),
          child: LinearProgressIndicator(
            value: v,
            minHeight: 12,
            backgroundColor: Colors.grey[200],
            valueColor: AlwaysStoppedAnimation(color),
          ),
        );
      },
    );
  }
}

// ─── Olasılık Satırı ───────────────────────────────────────────────────────────
class _ProbabilityRow extends StatelessWidget {
  final String label;
  final double value;   // 0-100
  final bool isSelected;
  final Color color;

  const _ProbabilityRow({
    required this.label,
    required this.value,
    required this.isSelected,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Row(
        children: [
          SizedBox(
            width: 80,
            child: Text(
              label,
              style: GoogleFonts.inter(
                fontSize: 13,
                fontWeight: isSelected ? FontWeight.w700 : FontWeight.w400,
                color: isSelected ? color : Colors.grey[600],
              ),
            ),
          ),
          Expanded(
            child: ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: TweenAnimationBuilder<double>(
                tween: Tween(begin: 0, end: value / 100),
                duration: const Duration(milliseconds: 700),
                curve: Curves.easeOutCubic,
                builder: (_, v, __) => LinearProgressIndicator(
                  value: v,
                  minHeight: 8,
                  backgroundColor: Colors.grey[200],
                  valueColor: AlwaysStoppedAnimation(
                    isSelected ? color : Colors.grey[400]!,
                  ),
                ),
              ),
            ),
          ),
          const SizedBox(width: 8),
          SizedBox(
            width: 48,
            child: Text(
              '${value.toStringAsFixed(1)}%',
              style: GoogleFonts.inter(
                fontSize: 12,
                fontWeight: isSelected ? FontWeight.w700 : FontWeight.w400,
                color: isSelected ? color : Colors.grey[500],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ─── Uyarı Banneri ─────────────────────────────────────────────────────────────
class _WarningBanner extends StatelessWidget {
  final bool isMelanoma;
  final Color color;

  const _WarningBanner({required this.isMelanoma, required this.color});

  @override
  Widget build(BuildContext context) {
    final message = isMelanoma
        ? '⚠️  Melanom belirtisi tespit edildi. Lütfen en kısa sürede bir dermatoloğa başvurun.'
        : '✅  Benign lezyon görünümü. Düzenli takip önerilir.';

    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: color.withOpacity(0.08),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withOpacity(0.25)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Expanded(
            child: Text(
              message,
              style: GoogleFonts.inter(
                fontSize: 13,
                color: color,
                fontWeight: FontWeight.w500,
                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
